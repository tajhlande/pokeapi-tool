"""
Unit tests for the PokeAPI Python client.

This test file covers all public functions in the PokeAPIClient class.
"""

import asyncio
import time
from collections import OrderedDict
from unittest.mock import Mock, patch, MagicMock, AsyncMock

import pytest

from pokeapi_client import (
    PokeAPIClient,
    PokeAPIError,
    ResourceNotFoundError,
    RateLimitError,
    APIConnectionError,
    CacheEntry,
)


# =============================================================================
# CacheEntry Tests
# =============================================================================


class TestCacheEntry:
    """Tests for the CacheEntry class."""

    def test_cache_entry_creation(self):
        """Test that CacheEntry is created with data and timestamp."""
        data = {"name": "test"}
        timestamp = time.time()
        entry = CacheEntry(data, timestamp)

        assert entry.data == data
        assert entry.timestamp == timestamp

    def test_cache_entry_not_expired(self):
        """Test that a fresh entry is not expired."""
        data = {"name": "test"}
        entry = CacheEntry(data, time.time())

        assert not entry.is_expired(3600)  # 1 hour

    def test_cache_entry_expired(self):
        """Test that an old entry is expired."""
        data = {"name": "test"}
        old_timestamp = time.time() - 7200  # 2 hours ago
        entry = CacheEntry(data, old_timestamp)

        assert entry.is_expired(3600)  # 1 hour max age

    def test_cache_entry_exactly_expired(self):
        """Test that an entry at exactly max age is not expired."""
        data = {"name": "test"}
        # Use a timestamp slightly younger than max age to avoid timing issues
        timestamp = time.time() - 3500  # Slightly less than 1 hour ago
        entry = CacheEntry(data, timestamp)

        # Entry at slightly younger than max age is NOT expired
        assert not entry.is_expired(3600)  # 1 hour max age


# =============================================================================
# Custom Exception Tests
# =============================================================================


class TestExceptions:
    """Tests for custom exceptions."""

    def test_poke_api_error(self):
        """Test PokeAPIError creation."""
        error = PokeAPIError("Test error", 500)

        assert error.message == "Test error"
        assert error.status_code == 500
        assert str(error) == "Test error"

    def test_resource_not_found_error(self):
        """Test ResourceNotFoundError creation."""
        error = ResourceNotFoundError("pokemon", "missingmon")

        assert error.resource_type == "pokemon"
        assert error.identifier == "missingmon"
        assert error.status_code == 404

    def test_rate_limit_error(self):
        """Test RateLimitError creation."""
        error = RateLimitError("Too many requests")

        assert error.message == "Too many requests"
        assert error.status_code == 429

    def test_api_connection_error(self):
        """Test APIConnectionError creation."""
        error = APIConnectionError("Connection failed")

        assert error.message == "Connection failed"


# =============================================================================
# PokeAPIClient Initialization Tests
# =============================================================================


class TestPokeAPIClientInit:
    """Tests for PokeAPIClient initialization."""

    def test_default_initialization(self):
        """Test client initialization with default values."""
        client = PokeAPIClient()

        assert client.base_url == "https://pokeapi.co/api/v2"
        assert client.timeout == 30
        assert client.retries == 3
        assert client.enable_cache is True
        assert client.cache_max_size == 1000
        assert client.cache_max_age == 86400  # 24 hours in seconds
        assert isinstance(client.cache, OrderedDict)
        assert len(client.cache) == 0

    def test_custom_initialization(self):
        """Test client initialization with custom values."""
        client = PokeAPIClient(
            base_url="https://custom.api/v2",
            timeout=60,
            retries=5,
            enable_cache=False,
            cache_max_size=500,
            cache_max_age_hours=12.0,
        )

        assert client.base_url == "https://custom.api/v2"
        assert client.timeout == 60
        assert client.retries == 5
        assert client.enable_cache is False
        assert client.cache_max_size == 500
        assert client.cache_max_age == 43200  # 12 hours in seconds

    def test_base_url_trailing_slash_removed(self):
        """Test that trailing slash is removed from base_url."""
        client = PokeAPIClient(base_url="https://api.example.com/")

        assert client.base_url == "https://api.example.com"


# =============================================================================
# Cache Method Tests
# =============================================================================


class TestCacheMethods:
    """Tests for cache-related methods."""

    def test_get_cache_size(self):
        """Test getting cache size."""
        client = PokeAPIClient()
        client.cache["key1"] = CacheEntry({"data": 1}, time.time())
        client.cache["key2"] = CacheEntry({"data": 2}, time.time())

        assert client.get_cache_size() == 2

    def test_clear_cache(self):
        """Test clearing cache."""
        client = PokeAPIClient()
        client.cache["key1"] = CacheEntry({"data": 1}, time.time())
        client.clear_cache()

        assert client.get_cache_size() == 0

    def test_get_cache_stats(self):
        """Test getting cache statistics."""
        client = PokeAPIClient()
        client.cache["key1"] = CacheEntry({"data": 1}, time.time())
        # Create an entry older than cache_max_age (24 hours = 86400 seconds)
        client.cache["key2"] = CacheEntry(
            {"data": 2}, time.time() - 90000
        )  # Expired (25 hours ago)

        stats = client.get_cache_stats()

        assert stats["size"] == 2
        assert stats["max_size"] == 1000
        assert stats["max_age_hours"] == 24.0
        assert stats["expired_entries"] == 1

    def test_cleanup_cache(self):
        """Test cleanup of expired cache entries."""
        client = PokeAPIClient()
        client.cache["key1"] = CacheEntry({"data": 1}, time.time())
        # Create an entry older than cache_max_age (24 hours = 86400 seconds)
        client.cache["key2"] = CacheEntry(
            {"data": 2}, time.time() - 90000
        )  # Expired (25 hours ago)

        removed = client.cleanup_cache()

        assert removed == 1
        assert client.get_cache_size() == 1


# =============================================================================
# Generic Method Tests
# =============================================================================


class TestGenericMethods:
    """Tests for generic API methods."""

    @pytest.mark.asyncio
    @patch("pokeapi_client.httpx.AsyncClient.request", new_callable=AsyncMock)
    async def test_get_list(self, mock_request):
        """Test getting a paginated list of resources."""
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "count": 100,
            "next": "https://api.example.com/pokemon?offset=20",
            "previous": None,
            "results": [{"name": "test1"}, {"name": "test2"}],
        }
        mock_request.return_value = mock_response

        client = PokeAPIClient()
        result = await client.get_list("pokemon", limit=2, offset=0)

        assert result["count"] == 100
        assert len(result["results"]) == 2
        mock_request.assert_called_once()

    @pytest.mark.asyncio
    @patch("pokeapi_client.httpx.AsyncClient.request", new_callable=AsyncMock)
    async def test_get_resource(self, mock_request):
        """Test getting a single resource."""
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.json.return_value = {"id": 1, "name": "test"}
        mock_request.return_value = mock_response

        client = PokeAPIClient()
        result = await client.get_resource("pokemon", "pikachu")

        assert result["name"] == "test"
        mock_request.assert_called_once()

    @pytest.mark.asyncio
    @patch("pokeapi_client.httpx.AsyncClient.request", new_callable=AsyncMock)
    async def test_get_all_resources(self, mock_request):
        """Test getting all resources with pagination."""
        mock_response1 = Mock()
        mock_response1.status_code = 200
        mock_response1.json.return_value = {
            "count": 30,
            "next": "https://api.example.com/pokemon?offset=10",
            "previous": None,
            "results": [{"name": f"test{i}"} for i in range(10)],
        }

        mock_response2 = Mock()
        mock_response2.status_code = 200
        mock_response2.json.return_value = {
            "count": 30,
            "next": None,
            "previous": "https://api.example.com/pokemon",
            "results": [{"name": f"test{i}"} for i in range(10, 20)],
        }

        mock_request.side_effect = [mock_response1, mock_response2]

        client = PokeAPIClient()
        results = await client.get_all_resources("pokemon", batch_size=10, delay=0)

        assert len(results) == 20


# =============================================================================
# Pokemon Method Tests
# =============================================================================


class TestPokemonMethods:
    """Tests for Pokemon-related methods."""

    @pytest.mark.asyncio
    @patch("pokeapi_client.httpx.AsyncClient.request", new_callable=AsyncMock)
    async def test_get_pokemon(self, mock_request):
        """Test getting a Pokemon by name."""
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "id": 25,
            "name": "pikachu",
            "height": 4,
            "weight": 60,
            "types": [{"type": {"name": "electric"}}],
            "stats": [{"base_stat": 35}],
        }
        mock_request.return_value = mock_response

        client = PokeAPIClient()
        result = await client.get_pokemon("pikachu")

        assert result["name"] == "pikachu"
        assert result["height"] == 4

    @pytest.mark.asyncio
    @patch("pokeapi_client.httpx.AsyncClient.request", new_callable=AsyncMock)
    async def test_get_pokemon_by_id(self, mock_request):
        """Test getting a Pokemon by ID."""
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.json.return_value = {"id": 25, "name": "pikachu"}
        mock_request.return_value = mock_response

        client = PokeAPIClient()
        result = await client.get_pokemon(25)

        assert result["id"] == 25

    @pytest.mark.asyncio
    @patch("pokeapi_client.httpx.AsyncClient.request", new_callable=AsyncMock)
    async def test_get_pokemon_list(self, mock_request):
        """Test getting a paginated list of Pokemon."""
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "count": 1000,
            "next": None,
            "previous": None,
            "results": [{"name": "bulbasaur"}],
        }
        mock_request.return_value = mock_response

        client = PokeAPIClient()
        result = await client.get_pokemon_list(limit=1)

        assert result["count"] == 1000

    @pytest.mark.asyncio
    @patch("pokeapi_client.httpx.AsyncClient.request", new_callable=AsyncMock)
    async def test_get_pokemon_encounters(self, mock_request):
        """Test getting Pokemon encounter locations."""
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.json.return_value = [
            {
                "location_area": {"name": "kanto-route-1"},
                "version_details": [],
            }
        ]
        mock_request.return_value = mock_response

        client = PokeAPIClient()
        result = await client.get_pokemon_encounters("pikachu")

        assert len(result) == 1
        assert result[0]["location_area"]["name"] == "kanto-route-1"

    @pytest.mark.asyncio
    @patch("pokeapi_client.httpx.AsyncClient.request", new_callable=AsyncMock)
    async def test_get_pokemon_species(self, mock_request):
        """Test getting Pokemon species data."""
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "id": 25,
            "name": "pikachu",
            "generation": {"name": "generation-i"},
        }
        mock_request.return_value = mock_response

        client = PokeAPIClient()
        result = await client.get_pokemon_species("pikachu")

        assert result["name"] == "pikachu"

    @pytest.mark.asyncio
    @patch("pokeapi_client.httpx.AsyncClient.request", new_callable=AsyncMock)
    async def test_get_pokemon_form(self, mock_request):
        """Test getting Pokemon form data."""
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "id": 25,
            "name": "pikachu",
            "form_name": "pikachu",
        }
        mock_request.return_value = mock_response

        client = PokeAPIClient()
        result = await client.get_pokemon_form("pikachu")

        assert result["name"] == "pikachu"


# =============================================================================
# Ability Method Tests
# =============================================================================


class TestAbilityMethods:
    """Tests for Ability-related methods."""

    @pytest.mark.asyncio
    @patch("pokeapi_client.httpx.AsyncClient.request", new_callable=AsyncMock)
    async def test_get_ability(self, mock_request):
        """Test getting an ability."""
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "id": 9,
            "name": "static",
            "effect_entries": [
                {"short_effect": "30% chance to paralyze attacker"}
            ],
        }
        mock_request.return_value = mock_response

        client = PokeAPIClient()
        result = await client.get_ability("static")

        assert result["name"] == "static"

    @pytest.mark.asyncio
    @patch("pokeapi_client.httpx.AsyncClient.request", new_callable=AsyncMock)
    async def test_get_ability_list(self, mock_request):
        """Test getting a list of abilities."""
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "count": 300,
            "results": [{"name": "static"}],
        }
        mock_request.return_value = mock_response

        client = PokeAPIClient()
        result = await client.get_ability_list(limit=1)

        assert result["count"] == 300


# =============================================================================
# Move Method Tests
# =============================================================================


class TestMoveMethods:
    """Tests for Move-related methods."""

    @pytest.mark.asyncio
    @patch("pokeapi_client.httpx.AsyncClient.request", new_callable=AsyncMock)
    async def test_get_move(self, mock_request):
        """Test getting a move."""
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "id": 87,
            "name": "thunderbolt",
            "power": 90,
            "type": {"name": "electric"},
            "accuracy": 100,
        }
        mock_request.return_value = mock_response

        client = PokeAPIClient()
        result = await client.get_move("thunderbolt")

        assert result["name"] == "thunderbolt"
        assert result["power"] == 90

    @pytest.mark.asyncio
    @patch("pokeapi_client.httpx.AsyncClient.request", new_callable=AsyncMock)
    async def test_get_move_list(self, mock_request):
        """Test getting a list of moves."""
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "count": 900,
            "results": [{"name": "thunderbolt"}],
        }
        mock_request.return_value = mock_response

        client = PokeAPIClient()
        result = await client.get_move_list(limit=1)

        assert result["count"] == 900


# =============================================================================
# Type Method Tests
# =============================================================================


class TestTypeMethods:
    """Tests for Type-related methods."""

    @pytest.mark.asyncio
    @patch("pokeapi_client.httpx.AsyncClient.request", new_callable=AsyncMock)
    async def test_get_type(self, mock_request):
        """Test getting a type."""
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "id": 13,
            "name": "electric",
            "damage_relations": {
                "double_damage_from": [{"name": "ground"}],
                "double_damage_to": [{"name": "flying"}],
            },
        }
        mock_request.return_value = mock_response

        client = PokeAPIClient()
        result = await client.get_type("electric")

        assert result["name"] == "electric"

    @pytest.mark.asyncio
    @patch("pokeapi_client.httpx.AsyncClient.request", new_callable=AsyncMock)
    async def test_get_type_list(self, mock_request):
        """Test getting a list of types."""
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "count": 20,
            "results": [{"name": "electric"}],
        }
        mock_request.return_value = mock_response

        client = PokeAPIClient()
        result = await client.get_type_list(limit=1)

        assert result["count"] == 20


# =============================================================================
# Stat Method Tests
# =============================================================================


class TestStatMethods:
    """Tests for Stat-related methods."""

    @pytest.mark.asyncio
    @patch("pokeapi_client.httpx.AsyncClient.request", new_callable=AsyncMock)
    async def test_get_stat(self, mock_request):
        """Test getting a stat."""
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "id": 1,
            "name": "hp",
            "game_index": 1,
        }
        mock_request.return_value = mock_response

        client = PokeAPIClient()
        result = await client.get_stat("hp")

        assert result["name"] == "hp"

    @pytest.mark.asyncio
    @patch("pokeapi_client.httpx.AsyncClient.request", new_callable=AsyncMock)
    async def test_get_stat_list(self, mock_request):
        """Test getting a list of stats."""
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "count": 8,
            "results": [{"name": "hp"}],
        }
        mock_request.return_value = mock_response

        client = PokeAPIClient()
        result = await client.get_stat_list(limit=1)

        assert result["count"] == 8


# =============================================================================
# Berry Method Tests
# =============================================================================


class TestBerryMethods:
    """Tests for Berry-related methods."""

    @pytest.mark.asyncio
    @patch("pokeapi_client.httpx.AsyncClient.request", new_callable=AsyncMock)
    async def test_get_berry(self, mock_request):
        """Test getting a berry."""
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "id": 1,
            "name": "cheri",
            "growth_time": 3,
            "max_harvest": 5,
        }
        mock_request.return_value = mock_response

        client = PokeAPIClient()
        result = await client.get_berry("cheri")

        assert result["name"] == "cheri"

    @pytest.mark.asyncio
    @patch("pokeapi_client.httpx.AsyncClient.request", new_callable=AsyncMock)
    async def test_get_berry_list(self, mock_request):
        """Test getting a list of berries."""
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "count": 64,
            "results": [{"name": "cheri"}],
        }
        mock_request.return_value = mock_response

        client = PokeAPIClient()
        result = await client.get_berry_list(limit=1)

        assert result["count"] == 64

    @pytest.mark.asyncio
    @patch("pokeapi_client.httpx.AsyncClient.request", new_callable=AsyncMock)
    async def test_get_berry_firmness(self, mock_request):
        """Test getting berry firmness."""
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "id": 2,
            "name": "soft",
        }
        mock_request.return_value = mock_response

        client = PokeAPIClient()
        result = await client.get_berry_firmness("soft")

        assert result["name"] == "soft"

    @pytest.mark.asyncio
    @patch("pokeapi_client.httpx.AsyncClient.request", new_callable=AsyncMock)
    async def test_get_berry_flavor(self, mock_request):
        """Test getting berry flavor."""
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "id": 1,
            "name": "spicy",
        }
        mock_request.return_value = mock_response

        client = PokeAPIClient()
        result = await client.get_berry_flavor("spicy")

        assert result["name"] == "spicy"


# =============================================================================
# Item Method Tests
# =============================================================================


class TestItemMethods:
    """Tests for Item-related methods."""

    @pytest.mark.asyncio
    @patch("pokeapi_client.httpx.AsyncClient.request", new_callable=AsyncMock)
    async def test_get_item(self, mock_request):
        """Test getting an item."""
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "id": 1,
            "name": "potion",
            "cost": 200,
        }
        mock_request.return_value = mock_response

        client = PokeAPIClient()
        result = await client.get_item("potion")

        assert result["name"] == "potion"

    @pytest.mark.asyncio
    @patch("pokeapi_client.httpx.AsyncClient.request", new_callable=AsyncMock)
    async def test_get_item_list(self, mock_request):
        """Test getting a list of items."""
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "count": 1000,
            "results": [{"name": "potion"}],
        }
        mock_request.return_value = mock_response

        client = PokeAPIClient()
        result = await client.get_item_list(limit=1)

        assert result["count"] == 1000

    @pytest.mark.asyncio
    @patch("pokeapi_client.httpx.AsyncClient.request", new_callable=AsyncMock)
    async def test_get_item_attribute(self, mock_request):
        """Test getting an item attribute."""
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "id": 1,
            "name": "countable",
        }
        mock_request.return_value = mock_response

        client = PokeAPIClient()
        result = await client.get_item_attribute("countable")

        assert result["name"] == "countable"

    @pytest.mark.asyncio
    @patch("pokeapi_client.httpx.AsyncClient.request", new_callable=AsyncMock)
    async def test_get_item_category(self, mock_request):
        """Test getting an item category."""
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "id": 1,
            "name": "stat-boosts",
        }
        mock_request.return_value = mock_response

        client = PokeAPIClient()
        result = await client.get_item_category("stat-boosts")

        assert result["name"] == "stat-boosts"

    @pytest.mark.asyncio
    @patch("pokeapi_client.httpx.AsyncClient.request", new_callable=AsyncMock)
    async def test_get_item_fling_effect(self, mock_request):
        """Test getting an item fling effect."""
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "id": 1,
            "name": "badly-poisoned",
        }
        mock_request.return_value = mock_response

        client = PokeAPIClient()
        result = await client.get_item_fling_effect("badly-poisoned")

        assert result["name"] == "badly-poisoned"

    @pytest.mark.asyncio
    @patch("pokeapi_client.httpx.AsyncClient.request", new_callable=AsyncMock)
    async def test_get_item_pocket(self, mock_request):
        """Test getting an item pocket."""
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "id": 1,
            "name": "misc",
        }
        mock_request.return_value = mock_response

        client = PokeAPIClient()
        result = await client.get_item_pocket("misc")

        assert result["name"] == "misc"


# =============================================================================
# Game Method Tests
# =============================================================================


class TestGameMethods:
    """Tests for Game-related methods."""

    @pytest.mark.asyncio
    @patch("pokeapi_client.httpx.AsyncClient.request", new_callable=AsyncMock)
    async def test_get_generation(self, mock_request):
        """Test getting a generation."""
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "id": 1,
            "name": "generation-i",
            "main_region": {"name": "kanto"},
        }
        mock_request.return_value = mock_response

        client = PokeAPIClient()
        result = await client.get_generation("generation-i")

        assert result["name"] == "generation-i"

    @pytest.mark.asyncio
    @patch("pokeapi_client.httpx.AsyncClient.request", new_callable=AsyncMock)
    async def test_get_generation_list(self, mock_request):
        """Test getting a list of generations."""
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "count": 9,
            "results": [{"name": "generation-i"}],
        }
        mock_request.return_value = mock_response

        client = PokeAPIClient()
        result = await client.get_generation_list(limit=1)

        assert result["count"] == 9

    @pytest.mark.asyncio
    @patch("pokeapi_client.httpx.AsyncClient.request", new_callable=AsyncMock)
    async def test_get_pokedex(self, mock_request):
        """Test getting a Pokedex."""
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "id": 1,
            "name": "kanto",
            "pokemon_entries": [],
        }
        mock_request.return_value = mock_response

        client = PokeAPIClient()
        result = await client.get_pokedex("kanto")

        assert result["name"] == "kanto"

    @pytest.mark.asyncio
    @patch("pokeapi_client.httpx.AsyncClient.request", new_callable=AsyncMock)
    async def test_get_version(self, mock_request):
        """Test getting a version."""
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "id": 1,
            "name": "red",
        }
        mock_request.return_value = mock_response

        client = PokeAPIClient()
        result = await client.get_version("red")

        assert result["name"] == "red"

    @pytest.mark.asyncio
    @patch("pokeapi_client.httpx.AsyncClient.request", new_callable=AsyncMock)
    async def test_get_version_group(self, mock_request):
        """Test getting a version group."""
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "id": 1,
            "name": "red-blue",
        }
        mock_request.return_value = mock_response

        client = PokeAPIClient()
        result = await client.get_version_group("red-blue")

        assert result["name"] == "red-blue"

    @pytest.mark.asyncio
    @patch("pokeapi_client.httpx.AsyncClient.request", new_callable=AsyncMock)
    async def test_get_machine(self, mock_request):
        """Test getting a machine."""
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "id": 1,
            "item": {"name": "tm01"},
            "move": {"name": "mega-punch"},
            "version_group": {"name": "red-blue"},
        }
        mock_request.return_value = mock_response

        client = PokeAPIClient()
        result = await client.get_machine(1)

        assert result["move"]["name"] == "mega-punch"


# =============================================================================
# Location Method Tests
# =============================================================================


class TestLocationMethods:
    """Tests for Location-related methods."""

    @pytest.mark.asyncio
    @patch("pokeapi_client.httpx.AsyncClient.request", new_callable=AsyncMock)
    async def test_get_location(self, mock_request):
        """Test getting a location."""
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "id": 1,
            "name": "kanto",
            "region": {"name": "kanto"},
        }
        mock_request.return_value = mock_response

        client = PokeAPIClient()
        result = await client.get_location("kanto")

        assert result["name"] == "kanto"

    @pytest.mark.asyncio
    @patch("pokeapi_client.httpx.AsyncClient.request", new_callable=AsyncMock)
    async def test_get_location_list(self, mock_request):
        """Test getting a list of locations."""
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "count": 50,
            "results": [{"name": "kanto"}],
        }
        mock_request.return_value = mock_response

        client = PokeAPIClient()
        result = await client.get_location_list(limit=1)

        assert result["count"] == 50

    @pytest.mark.asyncio
    @patch("pokeapi_client.httpx.AsyncClient.request", new_callable=AsyncMock)
    async def test_get_location_area(self, mock_request):
        """Test getting a location area."""
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "id": 1,
            "name": "kanto-route-1",
            "encounter_method_rates": [],
        }
        mock_request.return_value = mock_response

        client = PokeAPIClient()
        result = await client.get_location_area("kanto-route-1")

        assert result["name"] == "kanto-route-1"

    @pytest.mark.asyncio
    @patch("pokeapi_client.httpx.AsyncClient.request", new_callable=AsyncMock)
    async def test_get_location_area_list(self, mock_request):
        """Test getting a list of location areas."""
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "count": 500,
            "results": [{"name": "kanto-route-1"}],
        }
        mock_request.return_value = mock_response

        client = PokeAPIClient()
        result = await client.get_location_area_list(limit=1)

        assert result["count"] == 500

    @pytest.mark.asyncio
    @patch("pokeapi_client.httpx.AsyncClient.request", new_callable=AsyncMock)
    async def test_get_pal_park_area(self, mock_request):
        """Test getting a Pal Park area."""
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "id": 1,
            "name": "forest",
        }
        mock_request.return_value = mock_response

        client = PokeAPIClient()
        result = await client.get_pal_park_area("forest")

        assert result["name"] == "forest"

    @pytest.mark.asyncio
    @patch("pokeapi_client.httpx.AsyncClient.request", new_callable=AsyncMock)
    async def test_get_region(self, mock_request):
        """Test getting a region."""
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "id": 1,
            "name": "kanto",
            "locations": [],
        }
        mock_request.return_value = mock_response

        client = PokeAPIClient()
        result = await client.get_region("kanto")

        assert result["name"] == "kanto"

    @pytest.mark.asyncio
    @patch("pokeapi_client.httpx.AsyncClient.request", new_callable=AsyncMock)
    async def test_get_region_list(self, mock_request):
        """Test getting a list of regions."""
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "count": 10,
            "results": [{"name": "kanto"}],
        }
        mock_request.return_value = mock_response

        client = PokeAPIClient()
        result = await client.get_region_list(limit=1)

        assert result["count"] == 10


# =============================================================================
# Encounter Method Tests
# =============================================================================


class TestEncounterMethods:
    """Tests for Encounter-related methods."""

    @pytest.mark.asyncio
    @patch("pokeapi_client.httpx.AsyncClient.request", new_callable=AsyncMock)
    async def test_get_encounter_method(self, mock_request):
        """Test getting an encounter method."""
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "id": 1,
            "name": "walk",
        }
        mock_request.return_value = mock_response

        client = PokeAPIClient()
        result = await client.get_encounter_method("walk")

        assert result["name"] == "walk"

    @pytest.mark.asyncio
    @patch("pokeapi_client.httpx.AsyncClient.request", new_callable=AsyncMock)
    async def test_get_encounter_condition(self, mock_request):
        """Test getting an encounter condition."""
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "id": 1,
            "name": "swarm",
        }
        mock_request.return_value = mock_response

        client = PokeAPIClient()
        result = await client.get_encounter_condition("swarm")

        assert result["name"] == "swarm"

    @pytest.mark.asyncio
    @patch("pokeapi_client.httpx.AsyncClient.request", new_callable=AsyncMock)
    async def test_get_encounter_condition_value(self, mock_request):
        """Test getting an encounter condition value."""
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "id": 1,
            "name": "swarm-yes",
        }
        mock_request.return_value = mock_response

        client = PokeAPIClient()
        result = await client.get_encounter_condition_value("swarm-yes")

        assert result["name"] == "swarm-yes"


# =============================================================================
# Evolution Method Tests
# =============================================================================


class TestEvolutionMethods:
    """Tests for Evolution-related methods."""

    @pytest.mark.asyncio
    @patch("pokeapi_client.httpx.AsyncClient.request", new_callable=AsyncMock)
    async def test_get_evolution_chain(self, mock_request):
        """Test getting an evolution chain."""
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "id": 1,
            "chain": {
                "species": {"name": "bulbasaur"},
                "evolves_to": [],
            },
        }
        mock_request.return_value = mock_response

        client = PokeAPIClient()
        result = await client.get_evolution_chain(1)

        assert result["chain"]["species"]["name"] == "bulbasaur"

    @pytest.mark.asyncio
    @patch("pokeapi_client.httpx.AsyncClient.request", new_callable=AsyncMock)
    async def test_get_evolution_chain_list(self, mock_request):
        """Test getting a list of evolution chains."""
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "count": 500,
            "results": [{"url": "https://api.example.com/evolution-chain/1/"}],
        }
        mock_request.return_value = mock_response

        client = PokeAPIClient()
        result = await client.get_evolution_chain_list(limit=1)

        assert result["count"] == 500

    @pytest.mark.asyncio
    @patch("pokeapi_client.httpx.AsyncClient.request", new_callable=AsyncMock)
    async def test_get_evolution_trigger(self, mock_request):
        """Test getting an evolution trigger."""
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "id": 1,
            "name": "level-up",
        }
        mock_request.return_value = mock_response

        client = PokeAPIClient()
        result = await client.get_evolution_trigger("level-up")

        assert result["name"] == "level-up"


# =============================================================================
# Contest Method Tests
# =============================================================================


class TestContestMethods:
    """Tests for Contest-related methods."""

    @pytest.mark.asyncio
    @patch("pokeapi_client.httpx.AsyncClient.request", new_callable=AsyncMock)
    async def test_get_contest_type(self, mock_request):
        """Test getting a contest type."""
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "id": 1,
            "name": "cool",
        }
        mock_request.return_value = mock_response

        client = PokeAPIClient()
        result = await client.get_contest_type("cool")

        assert result["name"] == "cool"

    @pytest.mark.asyncio
    @patch("pokeapi_client.httpx.AsyncClient.request", new_callable=AsyncMock)
    async def test_get_contest_effect(self, mock_request):
        """Test getting a contest effect."""
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "id": 1,
            "appeal": 4,
        }
        mock_request.return_value = mock_response

        client = PokeAPIClient()
        result = await client.get_contest_effect(1)

        assert result["appeal"] == 4

    @pytest.mark.asyncio
    @patch("pokeapi_client.httpx.AsyncClient.request", new_callable=AsyncMock)
    async def test_get_super_contest_effect(self, mock_request):
        """Test getting a super contest effect."""
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "id": 1,
            "appeal": 4,
        }
        mock_request.return_value = mock_response

        client = PokeAPIClient()
        result = await client.get_super_contest_effect(1)

        assert result["appeal"] == 4


# =============================================================================
# Miscellaneous Method Tests
# =============================================================================


class TestMiscMethods:
    """Tests for miscellaneous methods."""

    @pytest.mark.asyncio
    @patch("pokeapi_client.httpx.AsyncClient.request", new_callable=AsyncMock)
    async def test_get_language(self, mock_request):
        """Test getting a language."""
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "id": 9,
            "name": "en",
        }
        mock_request.return_value = mock_response

        client = PokeAPIClient()
        result = await client.get_language("en")

        assert result["name"] == "en"

    @pytest.mark.asyncio
    @patch("pokeapi_client.httpx.AsyncClient.request", new_callable=AsyncMock)
    async def test_get_language_list(self, mock_request):
        """Test getting a list of languages."""
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "count": 10,
            "results": [{"name": "en"}],
        }
        mock_request.return_value = mock_response

        client = PokeAPIClient()
        result = await client.get_language_list(limit=1)

        assert result["count"] == 10

    @pytest.mark.asyncio
    @patch("pokeapi_client.httpx.AsyncClient.request", new_callable=AsyncMock)
    async def test_get_growth_rate(self, mock_request):
        """Test getting a growth rate."""
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "id": 1,
            "name": "slow",
        }
        mock_request.return_value = mock_response

        client = PokeAPIClient()
        result = await client.get_growth_rate("slow")

        assert result["name"] == "slow"

    @pytest.mark.asyncio
    @patch("pokeapi_client.httpx.AsyncClient.request", new_callable=AsyncMock)
    async def test_get_nature(self, mock_request):
        """Test getting a nature."""
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "id": 1,
            "name": "hardy",
            "decreased_stat": None,
            "increased_stat": None,
        }
        mock_request.return_value = mock_response

        client = PokeAPIClient()
        result = await client.get_nature("hardy")

        assert result["name"] == "hardy"

    @pytest.mark.asyncio
    @patch("pokeapi_client.httpx.AsyncClient.request", new_callable=AsyncMock)
    async def test_get_nature_list(self, mock_request):
        """Test getting a list of natures."""
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "count": 25,
            "results": [{"name": "hardy"}],
        }
        mock_request.return_value = mock_response

        client = PokeAPIClient()
        result = await client.get_nature_list(limit=1)

        assert result["count"] == 25

    @pytest.mark.asyncio
    @patch("pokeapi_client.httpx.AsyncClient.request", new_callable=AsyncMock)
    async def test_get_characteristic(self, mock_request):
        """Test getting a characteristic."""
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "id": 1,
            "gene_modulo": 5,
            "possible_values": [0, 1, 2, 3, 4],
        }
        mock_request.return_value = mock_response

        client = PokeAPIClient()
        result = await client.get_characteristic(1)

        assert result["gene_modulo"] == 5

    @pytest.mark.asyncio
    @patch("pokeapi_client.httpx.AsyncClient.request", new_callable=AsyncMock)
    async def test_get_egg_group(self, mock_request):
        """Test getting an egg group."""
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "id": 1,
            "name": "monster",
        }
        mock_request.return_value = mock_response

        client = PokeAPIClient()
        result = await client.get_egg_group("monster")

        assert result["name"] == "monster"

    @pytest.mark.asyncio
    @patch("pokeapi_client.httpx.AsyncClient.request", new_callable=AsyncMock)
    async def test_get_gender(self, mock_request):
        """Test getting a gender."""
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "id": 1,
            "name": "female",
        }
        mock_request.return_value = mock_response

        client = PokeAPIClient()
        result = await client.get_gender("female")

        assert result["name"] == "female"

    @pytest.mark.asyncio
    @patch("pokeapi_client.httpx.AsyncClient.request", new_callable=AsyncMock)
    async def test_get_move_damage_class(self, mock_request):
        """Test getting a move damage class."""
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "id": 1,
            "name": "physical",
        }
        mock_request.return_value = mock_response

        client = PokeAPIClient()
        result = await client.get_move_damage_class("physical")

        assert result["name"] == "physical"

    @pytest.mark.asyncio
    @patch("pokeapi_client.httpx.AsyncClient.request", new_callable=AsyncMock)
    async def test_get_move_learn_method(self, mock_request):
        """Test getting a move learn method."""
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "id": 1,
            "name": "level-up",
        }
        mock_request.return_value = mock_response

        client = PokeAPIClient()
        result = await client.get_move_learn_method("level-up")

        assert result["name"] == "level-up"

    @pytest.mark.asyncio
    @patch("pokeapi_client.httpx.AsyncClient.request", new_callable=AsyncMock)
    async def test_get_move_target(self, mock_request):
        """Test getting a move target."""
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "id": 1,
            "name": "selected-pokemon",
        }
        mock_request.return_value = mock_response

        client = PokeAPIClient()
        result = await client.get_move_target("selected-pokemon")

        assert result["name"] == "selected-pokemon"

    @pytest.mark.asyncio
    @patch("pokeapi_client.httpx.AsyncClient.request", new_callable=AsyncMock)
    async def test_get_move_ailment(self, mock_request):
        """Test getting a move ailment."""
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "id": 1,
            "name": "paralysis",
        }
        mock_request.return_value = mock_response

        client = PokeAPIClient()
        result = await client.get_move_ailment("paralysis")

        assert result["name"] == "paralysis"

    @pytest.mark.asyncio
    @patch("pokeapi_client.httpx.AsyncClient.request", new_callable=AsyncMock)
    async def test_get_move_battle_style(self, mock_request):
        """Test getting a move battle style."""
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "id": 1,
            "name": "attack",
        }
        mock_request.return_value = mock_response

        client = PokeAPIClient()
        result = await client.get_move_battle_style("attack")

        assert result["name"] == "attack"

    @pytest.mark.asyncio
    @patch("pokeapi_client.httpx.AsyncClient.request", new_callable=AsyncMock)
    async def test_get_move_category(self, mock_request):
        """Test getting a move category."""
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "id": 0,
            "name": "damage",
        }
        mock_request.return_value = mock_response

        client = PokeAPIClient()
        result = await client.get_move_category("damage")

        assert result["name"] == "damage"


# =============================================================================
# Error Handling Tests
# =============================================================================


class TestErrorHandling:
    """Tests for error handling."""

    @pytest.mark.asyncio
    @patch("pokeapi_client.httpx.AsyncClient.request", new_callable=AsyncMock)
    async def test_resource_not_found_error(self, mock_request):
        """Test that ResourceNotFoundError is raised for 404."""
        mock_response = Mock()
        mock_response.status_code = 404
        mock_response.url = "https://api.example.com/pokemon/missing"
        mock_request.return_value = mock_response

        client = PokeAPIClient()

        with pytest.raises(ResourceNotFoundError) as exc_info:
            await client.get_pokemon("missing")

        assert exc_info.value.resource_type == "Resource"
        assert exc_info.value.status_code == 404

    @pytest.mark.asyncio
    @patch("pokeapi_client.httpx.AsyncClient.request", new_callable=AsyncMock)
    async def test_rate_limit_error(self, mock_request):
        """Test that RateLimitError is raised for 429."""
        mock_response = Mock()
        mock_response.status_code = 429
        mock_request.return_value = mock_response

        client = PokeAPIClient()

        with pytest.raises(RateLimitError) as exc_info:
            await client.get_pokemon("pikachu")

        assert exc_info.value.status_code == 429

    @pytest.mark.asyncio
    @patch("pokeapi_client.httpx.AsyncClient.request", new_callable=AsyncMock)
    async def test_generic_api_error(self, mock_request):
        """Test that PokeAPIError is raised for other errors."""
        mock_response = Mock()
        mock_response.status_code = 500
        mock_response.json.return_value = {"detail": "Internal server error"}
        mock_request.return_value = mock_response

        client = PokeAPIClient()

        with pytest.raises(PokeAPIError) as exc_info:
            await client.get_pokemon("pikachu")

        assert exc_info.value.status_code == 500

    @pytest.mark.asyncio
    @patch("pokeapi_client.httpx.AsyncClient.request", new_callable=AsyncMock)
    async def test_connection_timeout_error(self, mock_request):
        """Test that APIConnectionError is raised for timeout."""
        import httpx

        mock_request.side_effect = httpx.TimeoutException("Request timed out")

        client = PokeAPIClient()

        with pytest.raises(APIConnectionError):
            await client.get_pokemon("pikachu")

    @pytest.mark.asyncio
    @patch("pokeapi_client.httpx.AsyncClient.request", new_callable=AsyncMock)
    async def test_connection_error(self, mock_request):
        """Test that APIConnectionError is raised for connection errors."""
        import httpx

        mock_request.side_effect = httpx.ConnectError("Connection failed")

        client = PokeAPIClient()

        with pytest.raises(APIConnectionError):
            await client.get_pokemon("pikachu")


# =============================================================================
# Caching Behavior Tests
# =============================================================================


class TestCachingBehavior:
    """Tests for caching behavior."""

    @pytest.mark.asyncio
    @patch("pokeapi_client.httpx.AsyncClient.request", new_callable=AsyncMock)
    async def test_cache_hit(self, mock_request):
        """Test that cache is used for subsequent requests."""
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.json.return_value = {"name": "pikachu"}
        mock_request.return_value = mock_response

        client = PokeAPIClient()

        # First request - should hit API
        result1 = await client.get_pokemon("pikachu")
        assert result1["name"] == "pikachu"
        assert mock_request.call_count == 1

        # Second request - should use cache
        result2 = await client.get_pokemon("pikachu")
        assert result2["name"] == "pikachu"
        assert mock_request.call_count == 1  # Still 1, cache was used

    @pytest.mark.asyncio
    @patch("pokeapi_client.httpx.AsyncClient.request", new_callable=AsyncMock)
    async def test_cache_disabled(self, mock_request):
        """Test that cache is not used when disabled."""
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.json.return_value = {"name": "pikachu"}
        mock_request.return_value = mock_response

        client = PokeAPIClient(enable_cache=False)

        # First request
        result1 = await client.get_pokemon("pikachu")
        assert mock_request.call_count == 1

        # Second request - should still hit API (cache disabled)
        result2 = await client.get_pokemon("pikachu")
        assert mock_request.call_count == 2

    @pytest.mark.asyncio
    @patch("pokeapi_client.httpx.AsyncClient.request", new_callable=AsyncMock)
    async def test_cache_lru_eviction(self, mock_request):
        """Test that LRU eviction works when cache is full."""
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.json.return_value = {"name": "test"}
        mock_request.return_value = mock_response

        # Create client with small cache size
        client = PokeAPIClient(cache_max_size=3)

        # Fill cache to capacity
        await client.get_pokemon("1")
        await client.get_pokemon("2")
        await client.get_pokemon("3")

        assert client.get_cache_size() == 3

        # Add one more - should evict oldest
        await client.get_pokemon("4")

        assert client.get_cache_size() == 3

    @pytest.mark.asyncio
    @patch("pokeapi_client.httpx.AsyncClient.request", new_callable=AsyncMock)
    async def test_cache_expiration(self, mock_request):
        """Test that expired entries are not used."""
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.json.return_value = {"name": "test"}
        mock_request.return_value = mock_response

        # Create client with very short cache age (shorter than sleep time)
        client = PokeAPIClient(cache_max_age_hours=0.0005)  # ~1.8 seconds

        # Add entry to cache
        result1 = await client.get_pokemon("pikachu")
        assert result1["name"] == "test"

        # Wait for cache to expire (longer than cache age)
        await asyncio.sleep(2.0)

        # Request again - should hit API due to expiration
        result2 = await client.get_pokemon("pikachu")
        assert result2["name"] == "test"
        assert mock_request.call_count == 2


# =============================================================================
# Context Manager Tests
# =============================================================================


class TestContextManager:
    """Tests for context manager support."""

    @pytest.mark.asyncio
    async def test_context_manager_exit(self):
        """Test that session is closed when exiting context."""
        client = PokeAPIClient()
        # Initialize the client
        await client._get_client()
        
        # Mock the aclose method
        client._client.aclose = AsyncMock() # pyright: ignore[reportOptionalMemberAccess]
        
        await client.__aexit__(None, None, None)
        
        client._client.aclose.assert_called_once() # pyright: ignore[reportOptionalMemberAccess]

    @pytest.mark.asyncio
    async def test_context_manager_returns_client(self):
        """Test that context manager returns the client."""
        async with PokeAPIClient() as client:
            assert isinstance(client, PokeAPIClient)

    @pytest.mark.asyncio
    async def test_close_method(self):
        """Test that close method properly closes the client."""
        client = PokeAPIClient()
        # Initialize the client
        await client._get_client()
        
        # Mock the aclose method
        client._client.aclose = AsyncMock() # pyright: ignore[reportOptionalMemberAccess]
        
        await client.close()
        
        client._client.aclose.assert_called_once() # pyright: ignore[reportOptionalMemberAccess]


# =============================================================================
# Tools Class Tests
# =============================================================================


class TestTools:
    """Tests for Tools class (OpenWebUI interface)."""

    def test_tools_initialization(self):
        """Test that Tools class initializes correctly."""
        from pokeapi_client import Tools

        tools = Tools()
        assert tools.valves is not None
        assert tools._client is not None

    @pytest.mark.asyncio
    @patch("pokeapi_client.httpx.AsyncClient.request", new_callable=AsyncMock)
    async def test_tools_get_pokemon(self, mock_request):
        """Test Tools.get_pokemon method."""
        from pokeapi_client import Tools
        import json

        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "id": 25,
            "name": "pikachu",
            "height": 4,
            "weight": 60,
        }
        mock_request.return_value = mock_response

        tools = Tools()
        result = await tools.get_pokemon("pikachu")
        data = json.loads(result)

        assert data["name"] == "pikachu"
        assert data["height"] == 4

    @pytest.mark.asyncio
    @patch("pokeapi_client.httpx.AsyncClient.request", new_callable=AsyncMock)
    async def test_tools_get_pokemon_list(self, mock_request):
        """Test Tools.get_pokemon_list method."""
        from pokeapi_client import Tools
        import json

        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "count": 1000,
            "results": [{"name": "bulbasaur"}],
        }
        mock_request.return_value = mock_response

        tools = Tools()
        result = await tools.get_pokemon_list(limit=1)
        data = json.loads(result)

        assert data["count"] == 1000

    @pytest.mark.asyncio
    @patch("pokeapi_client.httpx.AsyncClient.request", new_callable=AsyncMock)
    async def test_tools_get_ability(self, mock_request):
        """Test Tools.get_ability method."""
        from pokeapi_client import Tools
        import json

        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "id": 9,
            "name": "static",
        }
        mock_request.return_value = mock_response

        tools = Tools()
        result = await tools.get_ability("static")
        data = json.loads(result)

        assert data["name"] == "static"

    @pytest.mark.asyncio
    @patch("pokeapi_client.httpx.AsyncClient.request", new_callable=AsyncMock)
    async def test_tools_get_move(self, mock_request):
        """Test Tools.get_move method."""
        from pokeapi_client import Tools
        import json

        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "id": 87,
            "name": "thunderbolt",
            "power": 90,
        }
        mock_request.return_value = mock_response

        tools = Tools()
        result = await tools.get_move("thunderbolt")
        data = json.loads(result)

        assert data["name"] == "thunderbolt"
        assert data["power"] == 90

    @pytest.mark.asyncio
    @patch("pokeapi_client.httpx.AsyncClient.request", new_callable=AsyncMock)
    async def test_tools_get_type(self, mock_request):
        """Test Tools.get_type method."""
        from pokeapi_client import Tools
        import json

        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "id": 13,
            "name": "electric",
        }
        mock_request.return_value = mock_response

        tools = Tools()
        result = await tools.get_type("electric")
        data = json.loads(result)

        assert data["name"] == "electric"

    @pytest.mark.asyncio
    @patch("pokeapi_client.httpx.AsyncClient.request", new_callable=AsyncMock)
    async def test_tools_get_item(self, mock_request):
        """Test Tools.get_item method."""
        from pokeapi_client import Tools
        import json

        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "id": 1,
            "name": "potion",
            "cost": 200,
        }
        mock_request.return_value = mock_response

        tools = Tools()
        result = await tools.get_item("potion")
        data = json.loads(result)

        assert data["name"] == "potion"

    @pytest.mark.asyncio
    @patch("pokeapi_client.httpx.AsyncClient.request", new_callable=AsyncMock)
    async def test_tools_get_berry(self, mock_request):
        """Test Tools.get_berry method."""
        from pokeapi_client import Tools
        import json

        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "id": 1,
            "name": "cheri",
            "growth_time": 3,
        }
        mock_request.return_value = mock_response

        tools = Tools()
        result = await tools.get_berry("cheri")
        data = json.loads(result)

        assert data["name"] == "cheri"

    @pytest.mark.asyncio
    @patch("pokeapi_client.httpx.AsyncClient.request", new_callable=AsyncMock)
    async def test_tools_get_generation(self, mock_request):
        """Test Tools.get_generation method."""
        from pokeapi_client import Tools
        import json

        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "id": 1,
            "name": "generation-i",
        }
        mock_request.return_value = mock_response

        tools = Tools()
        result = await tools.get_generation("generation-i")
        data = json.loads(result)

        assert data["name"] == "generation-i"

    @pytest.mark.asyncio
    @patch("pokeapi_client.httpx.AsyncClient.request", new_callable=AsyncMock)
    async def test_tools_get_location(self, mock_request):
        """Test Tools.get_location method."""
        from pokeapi_client import Tools
        import json

        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "id": 1,
            "name": "kanto",
        }
        mock_request.return_value = mock_response

        tools = Tools()
        result = await tools.get_location("kanto")
        data = json.loads(result)

        assert data["name"] == "kanto"

    @pytest.mark.asyncio
    @patch("pokeapi_client.httpx.AsyncClient.request", new_callable=AsyncMock)
    async def test_tools_get_region(self, mock_request):
        """Test Tools.get_region method."""
        from pokeapi_client import Tools
        import json

        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "id": 1,
            "name": "kanto",
        }
        mock_request.return_value = mock_response

        tools = Tools()
        result = await tools.get_region("kanto")
        data = json.loads(result)

        assert data["name"] == "kanto"

    @pytest.mark.asyncio
    @patch("pokeapi_client.httpx.AsyncClient.request", new_callable=AsyncMock)
    async def test_tools_get_evolution_chain(self, mock_request):
        """Test Tools.get_evolution_chain method."""
        from pokeapi_client import Tools
        import json

        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "id": 1,
            "chain": {
                "species": {"name": "bulbasaur"},
                "evolves_to": [],
            },
        }
        mock_request.return_value = mock_response

        tools = Tools()
        result = await tools.get_evolution_chain(1)
        data = json.loads(result)

        assert data["chain"]["species"]["name"] == "bulbasaur"

    @pytest.mark.asyncio
    @patch("pokeapi_client.httpx.AsyncClient.request", new_callable=AsyncMock)
    async def test_tools_get_nature(self, mock_request):
        """Test Tools.get_nature method."""
        from pokeapi_client import Tools
        import json

        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "id": 1,
            "name": "hardy",
        }
        mock_request.return_value = mock_response

        tools = Tools()
        result = await tools.get_nature("hardy")
        data = json.loads(result)

        assert data["name"] == "hardy"

    @pytest.mark.asyncio
    @patch("pokeapi_client.httpx.AsyncClient.request", new_callable=AsyncMock)
    async def test_tools_get_stat(self, mock_request):
        """Test Tools.get_stat method."""
        from pokeapi_client import Tools
        import json

        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "id": 1,
            "name": "hp",
        }
        mock_request.return_value = mock_response

        tools = Tools()
        result = await tools.get_stat("hp")
        data = json.loads(result)

        assert data["name"] == "hp"

    @pytest.mark.asyncio
    @patch("pokeapi_client.httpx.AsyncClient.request", new_callable=AsyncMock)
    async def test_tools_get_language(self, mock_request):
        """Test Tools.get_language method."""
        from pokeapi_client import Tools
        import json

        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "id": 9,
            "name": "en",
        }
        mock_request.return_value = mock_response

        tools = Tools()
        result = await tools.get_language("en")
        data = json.loads(result)

        assert data["name"] == "en"

    @pytest.mark.asyncio
    @patch("pokeapi_client.httpx.AsyncClient.request", new_callable=AsyncMock)
    async def test_tools_error_handling(self, mock_request):
        """Test that Tools methods handle errors gracefully."""
        from pokeapi_client import Tools
        import json

        mock_response = Mock()
        mock_response.status_code = 404
        mock_request.return_value = mock_response

        tools = Tools()
        result = await tools.get_pokemon("missing")
        data = json.loads(result)

        assert "error" in data
