"""
title: PokeAPI Client
author: PokeAPI Tool
author_url: https://github.com/tajhlande/pokeapi-tool
git_url: https://github.com/tajhlande/pokeapi-tool.git
description: An Open WebUI tool implementation of a Python client for the PokeAPI v2 REST API that provides access to Pokémon data including abilities, moves, types, items, berries, and more.
required_open_webui_version: 0.8.0
version: 1.1.0
license: MIT
"""

import asyncio
import time
from collections import OrderedDict
from typing import Any, Dict, List, Optional, Union
from urllib.parse import urljoin

try:
    import httpx
except ImportError:
    raise ImportError(
        "The 'httpx' library is required. Install it with: pip install httpx"
    )

try:
    from pydantic import BaseModel, Field
except ImportError:
    raise ImportError(
        "The 'pydantic' library is required. Install it with: pip install pydantic"
    )


# =============================================================================
# Custom Exceptions
# =============================================================================


class PokeAPIError(Exception):
    """Base exception for PokeAPI errors."""

    def __init__(self, message: str, status_code: Optional[int] = None):
        self.message = message
        self.status_code = status_code
        super().__init__(self.message)


class ResourceNotFoundError(PokeAPIError):
    """Exception raised when a resource is not found (404)."""

    def __init__(self, resource_type: str, identifier: Union[str, int]):
        self.resource_type = resource_type
        self.identifier = identifier
        message = f"{resource_type} '{identifier}' not found"
        super().__init__(message, status_code=404)


class RateLimitError(PokeAPIError):
    """Exception raised when rate limit is exceeded (429)."""

    def __init__(self, message: str = "Rate limit exceeded. Please try again later."):
        super().__init__(message, status_code=429)


class APIConnectionError(PokeAPIError):
    """Exception raised when there's a connection error with the API."""

    def __init__(self, message: str = "Failed to connect to PokeAPI"):
        super().__init__(message)


# =============================================================================
# Cache Classes
# =============================================================================


class CacheEntry:
    """Represents a cached API response with timestamp."""

    def __init__(self, data: Any, timestamp: float):
        self.data = data
        self.timestamp = timestamp

    def is_expired(self, max_age_seconds: float) -> bool:
        """Check if cache entry has expired."""
        return time.time() - self.timestamp > max_age_seconds


# =============================================================================
# Main PokeAPIClient Class (Internal implementation)
# =============================================================================


class PokeAPIClient:
    """
    Internal PokeAPI client implementation.

    This class provides the core functionality for accessing the PokeAPI.
    It is used by the Tools class to expose functionality to OpenWebUI.
    """

    def __init__(
        self,
        base_url: str = "https://pokeapi.co/api/v2",
        timeout: int = 30,
        retries: int = 3,
        enable_cache: bool = True,
        cache_max_size: int = 1000,
        cache_max_age_hours: float = 24.0,
    ):
        """Initialize the PokeAPI client."""
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.retries = retries
        self.enable_cache = enable_cache
        self.cache_max_size = cache_max_size
        self.cache_max_age = cache_max_age_hours * 3600  # Convert to seconds
        self.cache: OrderedDict[str, CacheEntry] = OrderedDict()
        self._client: Optional[httpx.AsyncClient] = None

    async def _get_client(self) -> httpx.AsyncClient:
        """Get or create the async httpx client."""
        if self._client is None:
            self._client = httpx.AsyncClient(
                timeout=self.timeout,
                limits=httpx.Limits(max_connections=100, max_keepalive_connections=20),
            )
        return self._client

    def _get_from_cache(self, cache_key: str) -> Optional[Any]:
        """Retrieve a value from cache if it exists and is not expired."""
        if cache_key not in self.cache:
            return None

        entry = self.cache[cache_key]

        # Check if entry is expired
        if entry.is_expired(self.cache_max_age):
            del self.cache[cache_key]
            return None

        # Move to end to mark as recently used (LRU)
        self.cache.move_to_end(cache_key)
        return entry.data

    def _set_cache(self, cache_key: str, data: Any) -> None:
        """Store a value in cache, enforcing size limit and removing expired entries."""
        # Remove expired entries first
        self._cleanup_expired_entries()

        # If key already exists, update it
        if cache_key in self.cache:
            del self.cache[cache_key]

        # Enforce size limit (LRU eviction)
        while len(self.cache) >= self.cache_max_size:
            self.cache.popitem(last=False)  # Remove oldest entry

        # Add new entry
        self.cache[cache_key] = CacheEntry(data, time.time())

    def _cleanup_expired_entries(self) -> None:
        """Remove all expired entries from cache."""
        expired_keys = [
            key
            for key, entry in self.cache.items()
            if entry.is_expired(self.cache_max_age)
        ]
        for key in expired_keys:
            del self.cache[key]

    async def _make_request(
        self,
        method: str,
        endpoint: str,
        params: Optional[Dict[str, Any]] = None,
        use_cache: bool = True,
    ) -> Any:
        """Make an HTTP request to the PokeAPI."""
        url = urljoin(self.base_url + "/", endpoint)
        cache_key = f"{method}:{url}:{str(params)}"

        # Check cache for GET requests
        if method.upper() == "GET" and use_cache and self.enable_cache:
            cached_data = self._get_from_cache(cache_key)
            if cached_data is not None:
                return cached_data

        client = await self._get_client()

        try:
            response = await client.request(
                method=method,
                url=url,
                params=params,
            )
            self._handle_response(response)

            data = response.json()

            # Cache the response
            if method.upper() == "GET" and use_cache and self.enable_cache:
                self._set_cache(cache_key, data)

            return data

        except httpx.TimeoutException:
            raise APIConnectionError(f"Request timed out after {self.timeout} seconds")
        except httpx.ConnectError as e:
            raise APIConnectionError(f"Failed to connect to PokeAPI: {str(e)}")
        except httpx.HTTPError as e:
            raise APIConnectionError(f"Request failed: {str(e)}")

    def _handle_response(self, response: httpx.Response) -> None:
        """Handle the HTTP response."""
        if response.status_code == 200:
            return
        elif response.status_code == 404:
            raise ResourceNotFoundError("Resource", str(response.url))
        elif response.status_code == 429:
            raise RateLimitError()
        else:
            try:
                error_data = response.json()
                message = error_data.get("detail", "Unknown error")
            except ValueError:
                message = response.text or "Unknown error"
            raise PokeAPIError(
                f"API error (status {response.status_code}): {message}",
                status_code=response.status_code,
            )

    async def get_list(
        self, endpoint: str, limit: int = 20, offset: int = 0
    ) -> Dict[str, Any]:
        """Get a paginated list of resources."""
        params = {"limit": limit, "offset": offset}
        return await self._make_request("GET", endpoint, params=params)

    async def get_all_resources(
        self, endpoint: str, batch_size: int = 100, delay: float = 0.1
    ) -> List[Dict[str, Any]]:
        """Get all resources from an endpoint, handling pagination automatically."""
        all_results = []
        offset = 0

        while True:
            response = await self.get_list(endpoint, limit=batch_size, offset=offset)
            all_results.extend(response["results"])

            if response["next"] is None:
                break

            offset += batch_size
            if delay > 0:
                await asyncio.sleep(delay)

        return all_results

    async def get_resource(self, endpoint: str, identifier: Union[str, int]) -> Dict[str, Any]:
        """Get a single resource by ID or name."""
        resource_path = f"{endpoint}/{identifier}"
        return await self._make_request("GET", resource_path)

    async def get_pokemon(self, identifier: Union[str, int]) -> Dict[str, Any]:
        """Get detailed information about a Pokémon."""
        return await self.get_resource("pokemon", identifier)

    async def get_pokemon_list(self, limit: int = 20, offset: int = 0) -> Dict[str, Any]:
        """Get a paginated list of Pokémon."""
        return await self.get_list("pokemon", limit, offset)

    async def get_pokemon_encounters(
        self, identifier: Union[str, int]
    ) -> List[Dict[str, Any]]:
        """Get location areas where a Pokémon can be encountered."""
        resource_path = f"pokemon/{identifier}/encounters"
        return await self._make_request("GET", resource_path)

    async def get_pokemon_species(self, identifier: Union[str, int]) -> Dict[str, Any]:
        """Get detailed information about a Pokémon species."""
        return await self.get_resource("pokemon-species", identifier)

    async def get_pokemon_form(self, identifier: Union[str, int]) -> Dict[str, Any]:
        """Get detailed information about a Pokémon form."""
        return await self.get_resource("pokemon-form", identifier)

    async def get_ability(self, identifier: Union[str, int]) -> Dict[str, Any]:
        """Get detailed information about a Pokémon ability."""
        return await self.get_resource("ability", identifier)

    async def get_ability_list(self, limit: int = 20, offset: int = 0) -> Dict[str, Any]:
        """Get a paginated list of abilities."""
        return await self.get_list("ability", limit, offset)

    async def get_move(self, identifier: Union[str, int]) -> Dict[str, Any]:
        """Get detailed information about a Pokémon move."""
        return await self.get_resource("move", identifier)

    async def get_move_list(self, limit: int = 20, offset: int = 0) -> Dict[str, Any]:
        """Get a paginated list of moves."""
        return await self.get_list("move", limit, offset)

    async def get_type(self, identifier: Union[str, int]) -> Dict[str, Any]:
        """Get detailed information about a Pokémon type."""
        return await self.get_resource("type", identifier)

    async def get_type_list(self, limit: int = 20, offset: int = 0) -> Dict[str, Any]:
        """Get a paginated list of types."""
        return await self.get_list("type", limit, offset)

    async def get_stat(self, identifier: Union[str, int]) -> Dict[str, Any]:
        """Get detailed information about a Pokémon stat."""
        return await self.get_resource("stat", identifier)

    async def get_stat_list(self, limit: int = 20, offset: int = 0) -> Dict[str, Any]:
        """Get a paginated list of stats."""
        return await self.get_list("stat", limit, offset)

    async def get_berry(self, identifier: Union[str, int]) -> Dict[str, Any]:
        """Get detailed information about a berry."""
        return await self.get_resource("berry", identifier)

    async def get_berry_list(self, limit: int = 20, offset: int = 0) -> Dict[str, Any]:
        """Get a paginated list of berries."""
        return await self.get_list("berry", limit, offset)

    async def get_berry_firmness(self, identifier: Union[str, int]) -> Dict[str, Any]:
        """Get detailed information about berry firmness."""
        return await self.get_resource("berry-firmness", identifier)

    async def get_berry_flavor(self, identifier: Union[str, int]) -> Dict[str, Any]:
        """Get detailed information about berry flavor."""
        return await self.get_resource("berry-flavor", identifier)

    async def get_item(self, identifier: Union[str, int]) -> Dict[str, Any]:
        """Get detailed information about an item."""
        return await self.get_resource("item", identifier)

    async def get_item_list(self, limit: int = 20, offset: int = 0) -> Dict[str, Any]:
        """Get a paginated list of items."""
        return await self.get_list("item", limit, offset)

    async def get_item_attribute(self, identifier: Union[str, int]) -> Dict[str, Any]:
        """Get detailed information about an item attribute."""
        return await self.get_resource("item-attribute", identifier)

    async def get_item_category(self, identifier: Union[str, int]) -> Dict[str, Any]:
        """Get detailed information about an item category."""
        return await self.get_resource("item-category", identifier)

    async def get_item_fling_effect(self, identifier: Union[str, int]) -> Dict[str, Any]:
        """Get detailed information about an item fling effect."""
        return await self.get_resource("item-fling-effect", identifier)

    async def get_item_pocket(self, identifier: Union[str, int]) -> Dict[str, Any]:
        """Get detailed information about an item pocket."""
        return await self.get_resource("item-pocket", identifier)

    async def get_generation(self, identifier: Union[str, int]) -> Dict[str, Any]:
        """Get detailed information about a generation."""
        return await self.get_resource("generation", identifier)

    async def get_generation_list(self, limit: int = 20, offset: int = 0) -> Dict[str, Any]:
        """Get a paginated list of generations."""
        return await self.get_list("generation", limit, offset)

    async def get_pokedex(self, identifier: Union[str, int]) -> Dict[str, Any]:
        """Get detailed information about a Pokédex."""
        return await self.get_resource("pokedex", identifier)

    async def get_version(self, identifier: Union[str, int]) -> Dict[str, Any]:
        """Get detailed information about a game version."""
        return await self.get_resource("version", identifier)

    async def get_version_group(self, identifier: Union[str, int]) -> Dict[str, Any]:
        """Get detailed information about a version group."""
        return await self.get_resource("version-group", identifier)

    async def get_machine(self, identifier: Union[str, int]) -> Dict[str, Any]:
        """Get detailed information about a machine."""
        return await self.get_resource("machine", identifier)

    async def get_location(self, identifier: Union[str, int]) -> Dict[str, Any]:
        """Get detailed information about a location."""
        return await self.get_resource("location", identifier)

    async def get_location_list(self, limit: int = 20, offset: int = 0) -> Dict[str, Any]:
        """Get a paginated list of locations."""
        return await self.get_list("location", limit, offset)

    async def get_location_area(self, identifier: Union[str, int]) -> Dict[str, Any]:
        """Get detailed information about a location area."""
        return await self.get_resource("location-area", identifier)

    async def get_location_area_list(self, limit: int = 20, offset: int = 0) -> Dict[str, Any]:
        """Get a paginated list of location areas."""
        return await self.get_list("location-area", limit, offset)

    async def get_pal_park_area(self, identifier: Union[str, int]) -> Dict[str, Any]:
        """Get detailed information about a Pal Park area."""
        return await self.get_resource("pal-park-area", identifier)

    async def get_region(self, identifier: Union[str, int]) -> Dict[str, Any]:
        """Get detailed information about a region."""
        return await self.get_resource("region", identifier)

    async def get_region_list(self, limit: int = 20, offset: int = 0) -> Dict[str, Any]:
        """Get a paginated list of regions."""
        return await self.get_list("region", limit, offset)

    async def get_encounter_method(self, identifier: Union[str, int]) -> Dict[str, Any]:
        """Get detailed information about an encounter method."""
        return await self.get_resource("encounter-method", identifier)

    async def get_encounter_condition(self, identifier: Union[str, int]) -> Dict[str, Any]:
        """Get detailed information about an encounter condition."""
        return await self.get_resource("encounter-condition", identifier)

    async def get_encounter_condition_value(
        self, identifier: Union[str, int]
    ) -> Dict[str, Any]:
        """Get detailed information about an encounter condition value."""
        return await self.get_resource("encounter-condition-value", identifier)

    async def get_evolution_chain(self, identifier: int) -> Dict[str, Any]:
        """Get detailed information about an evolution chain."""
        return await self.get_resource("evolution-chain", identifier)

    async def get_evolution_chain_list(self, limit: int = 20, offset: int = 0) -> Dict[str, Any]:
        """Get a paginated list of evolution chains."""
        return await self.get_list("evolution-chain", limit, offset)

    async def get_evolution_trigger(self, identifier: Union[str, int]) -> Dict[str, Any]:
        """Get detailed information about an evolution trigger."""
        return await self.get_resource("evolution-trigger", identifier)

    async def get_contest_type(self, identifier: Union[str, int]) -> Dict[str, Any]:
        """Get detailed information about a contest type."""
        return await self.get_resource("contest-type", identifier)

    async def get_contest_effect(self, identifier: Union[str, int]) -> Dict[str, Any]:
        """Get detailed information about a contest effect."""
        return await self.get_resource("contest-effect", identifier)

    async def get_super_contest_effect(self, identifier: Union[str, int]) -> Dict[str, Any]:
        """Get detailed information about a super contest effect."""
        return await self.get_resource("super-contest-effect", identifier)

    async def get_language(self, identifier: Union[str, int]) -> Dict[str, Any]:
        """Get detailed information about a language."""
        return await self.get_resource("language", identifier)

    async def get_language_list(self, limit: int = 20, offset: int = 0) -> Dict[str, Any]:
        """Get a paginated list of languages."""
        return await self.get_list("language", limit, offset)

    async def get_growth_rate(self, identifier: Union[str, int]) -> Dict[str, Any]:
        """Get detailed information about a growth rate."""
        return await self.get_resource("growth-rate", identifier)

    async def get_nature(self, identifier: Union[str, int]) -> Dict[str, Any]:
        """Get detailed information about a nature."""
        return await self.get_resource("nature", identifier)

    async def get_nature_list(self, limit: int = 20, offset: int = 0) -> Dict[str, Any]:
        """Get a paginated list of natures."""
        return await self.get_list("nature", limit, offset)

    async def get_characteristic(self, identifier: Union[str, int]) -> Dict[str, Any]:
        """Get detailed information about a characteristic."""
        return await self.get_resource("characteristic", identifier)

    async def get_egg_group(self, identifier: Union[str, int]) -> Dict[str, Any]:
        """Get detailed information about an egg group."""
        return await self.get_resource("egg-group", identifier)

    async def get_gender(self, identifier: Union[str, int]) -> Dict[str, Any]:
        """Get detailed information about a gender."""
        return await self.get_resource("gender", identifier)

    async def get_move_damage_class(self, identifier: Union[str, int]) -> Dict[str, Any]:
        """Get detailed information about a move damage class."""
        return await self.get_resource("move-damage-class", identifier)

    async def get_move_learn_method(self, identifier: Union[str, int]) -> Dict[str, Any]:
        """Get detailed information about a move learn method."""
        return await self.get_resource("move-learn-method", identifier)

    async def get_move_target(self, identifier: Union[str, int]) -> Dict[str, Any]:
        """Get detailed information about a move target."""
        return await self.get_resource("move-target", identifier)

    async def get_move_ailment(self, identifier: Union[str, int]) -> Dict[str, Any]:
        """Get detailed information about a move ailment."""
        return await self.get_resource("move-ailment", identifier)

    async def get_move_battle_style(self, identifier: Union[str, int]) -> Dict[str, Any]:
        """Get detailed information about a move battle style."""
        return await self.get_resource("move-battle-style", identifier)

    async def get_move_category(self, identifier: Union[str, int]) -> Dict[str, Any]:
        """Get detailed information about a move category."""
        return await self.get_resource("move-category", identifier)

    def clear_cache(self) -> None:
        """Clear the in-memory cache."""
        self.cache.clear()

    def get_cache_size(self) -> int:
        """Get the number of items in the cache."""
        return len(self.cache)

    def get_cache_stats(self) -> Dict[str, Any]:
        """Get statistics about the cache."""
        expired_count = sum(
            1
            for entry in self.cache.values()
            if entry.is_expired(self.cache_max_age)
        )
        return {
            "size": len(self.cache),
            "max_size": self.cache_max_size,
            "max_age_hours": self.cache_max_age / 3600,
            "expired_entries": expired_count,
        }

    def cleanup_cache(self) -> int:
        """Remove expired entries from the cache."""
        initial_size = len(self.cache)
        self._cleanup_expired_entries()
        return initial_size - len(self.cache)

    async def close(self) -> None:
        """Close the HTTP session."""
        if self._client is not None:
            await self._client.aclose()

    async def __aenter__(self):
        """Async context manager entry."""
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        """Async context manager exit."""
        await self.close()


# =============================================================================
# OpenWebUI Tools Class
# =============================================================================


class Tools:
    """
    PokeAPI Tools for OpenWebUI.

    This class provides tool methods that can be used by LLMs to access
    Pokémon data from the PokeAPI.
    """

    def __init__(self):
        """Initialize the Tool."""
        self.valves = self.Valves()
        self._client = PokeAPIClient(
            base_url=self.valves.base_url,
            timeout=self.valves.timeout,
            retries=self.valves.retries,
            enable_cache=self.valves.enable_cache,
            cache_max_size=self.valves.cache_max_size,
            cache_max_age_hours=self.valves.cache_max_age_hours,
        )

    class Valves(BaseModel):
        """Configuration valves for the PokeAPI tool."""
        base_url: str = Field(
            default="https://pokeapi.co/api/v2",
            description="The base URL for the PokeAPI"
        )
        timeout: int = Field(
            default=30,
            description="Request timeout in seconds"
        )
        retries: int = Field(
            default=3,
            description="Number of retry attempts for failed requests"
        )
        enable_cache: bool = Field(
            default=True,
            description="Whether to enable in-memory caching"
        )
        cache_max_size: int = Field(
            default=1000,
            description="Maximum number of cache entries"
        )
        cache_max_age_hours: float = Field(
            default=24.0,
            description="Maximum cache entry lifetime in hours"
        )

    # =========================================================================
    # Pokemon Tools
    # =========================================================================

    async def get_pokemon(self, identifier: Union[str, int]) -> str:
        """
        Get detailed information about a Pokémon.

        :param identifier: The ID or name of the Pokémon (e.g., 'pikachu' or 25)
        :return: JSON string containing Pokémon data
        """
        import json
        try:
            result = await self._client.get_pokemon(identifier)
            return json.dumps(result, indent=2)
        except Exception as e:
            return json.dumps({"error": str(e)})

    async def get_pokemon_list(self, limit: int = 20, offset: int = 0) -> str:
        """
        Get a paginated list of Pokémon.

        :param limit: Maximum number of results per page (default: 20)
        :param offset: Number of results to skip (default: 0)
        :return: JSON string containing paginated list of Pokémon
        """
        import json
        try:
            result = await self._client.get_pokemon_list(limit=limit, offset=offset)
            return json.dumps(result, indent=2)
        except Exception as e:
            return json.dumps({"error": str(e)})

    async def get_pokemon_encounters(self, identifier: Union[str, int]) -> str:
        """
        Get location areas where a Pokémon can be encountered.

        :param identifier: The ID or name of the Pokémon
        :return: JSON string containing encounter details with location areas
        """
        import json
        try:
            result = await self._client.get_pokemon_encounters(identifier)
            return json.dumps(result, indent=2)
        except Exception as e:
            return json.dumps({"error": str(e)})

    async def get_pokemon_species(self, identifier: Union[str, int]) -> str:
        """
        Get detailed information about a Pokémon species.

        :param identifier: The ID or name of the Pokémon species
        :return: JSON string containing species data
        """
        import json
        try:
            result = await self._client.get_pokemon_species(identifier)
            return json.dumps(result, indent=2)
        except Exception as e:
            return json.dumps({"error": str(e)})

    # =========================================================================
    # Ability Tools
    # =========================================================================

    async def get_ability(self, identifier: Union[str, int]) -> str:
        """
        Get detailed information about a Pokémon ability.

        :param identifier: The ID or name of the ability
        :return: JSON string containing ability data
        """
        import json
        try:
            result = await self._client.get_ability(identifier)
            return json.dumps(result, indent=2)
        except Exception as e:
            return json.dumps({"error": str(e)})

    async def get_ability_list(self, limit: int = 20, offset: int = 0) -> str:
        """
        Get a paginated list of abilities.

        :param limit: Maximum number of results per page (default: 20)
        :param offset: Number of results to skip (default: 0)
        :return: JSON string containing paginated list of abilities
        """
        import json
        try:
            result = await self._client.get_ability_list(limit=limit, offset=offset)
            return json.dumps(result, indent=2)
        except Exception as e:
            return json.dumps({"error": str(e)})

    # =========================================================================
    # Move Tools
    # =========================================================================

    async def get_move(self, identifier: Union[str, int]) -> str:
        """
        Get detailed information about a Pokémon move.

        :param identifier: The ID or name of the move
        :return: JSON string containing move data
        """
        import json
        try:
            result = await self._client.get_move(identifier)
            return json.dumps(result, indent=2)
        except Exception as e:
            return json.dumps({"error": str(e)})

    async def get_move_list(self, limit: int = 20, offset: int = 0) -> str:
        """
        Get a paginated list of moves.

        :param limit: Maximum number of results per page (default: 20)
        :param offset: Number of results to skip (default: 0)
        :return: JSON string containing paginated list of moves
        """
        import json
        try:
            result = await self._client.get_move_list(limit=limit, offset=offset)
            return json.dumps(result, indent=2)
        except Exception as e:
            return json.dumps({"error": str(e)})

    # =========================================================================
    # Type Tools
    # =========================================================================

    async def get_type(self, identifier: Union[str, int]) -> str:
        """
        Get detailed information about a Pokémon type.

        :param identifier: The ID or name of the type
        :return: JSON string containing type data including damage relations
        """
        import json
        try:
            result = await self._client.get_type(identifier)
            return json.dumps(result, indent=2)
        except Exception as e:
            return json.dumps({"error": str(e)})

    async def get_type_list(self, limit: int = 20, offset: int = 0) -> str:
        """
        Get a paginated list of types.

        :param limit: Maximum number of results per page (default: 20)
        :param offset: Number of results to skip (default: 0)
        :return: JSON string containing paginated list of types
        """
        import json
        try:
            result = await self._client.get_type_list(limit=limit, offset=offset)
            return json.dumps(result, indent=2)
        except Exception as e:
            return json.dumps({"error": str(e)})

    # =========================================================================
    # Item Tools
    # =========================================================================

    async def get_item(self, identifier: Union[str, int]) -> str:
        """
        Get detailed information about an item.

        :param identifier: The ID or name of the item
        :return: JSON string containing item data
        """
        import json
        try:
            result = await self._client.get_item(identifier)
            return json.dumps(result, indent=2)
        except Exception as e:
            return json.dumps({"error": str(e)})

    async def get_item_list(self, limit: int = 20, offset: int = 0) -> str:
        """
        Get a paginated list of items.

        :param limit: Maximum number of results per page (default: 20)
        :param offset: Number of results to skip (default: 0)
        :return: JSON string containing paginated list of items
        """
        import json
        try:
            result = await self._client.get_item_list(limit=limit, offset=offset)
            return json.dumps(result, indent=2)
        except Exception as e:
            return json.dumps({"error": str(e)})

    # =========================================================================
    # Berry Tools
    # =========================================================================

    async def get_berry(self, identifier: Union[str, int]) -> str:
        """
        Get detailed information about a berry.

        :param identifier: The ID or name of the berry
        :return: JSON string containing berry data
        """
        import json
        try:
            result = await self._client.get_berry(identifier)
            return json.dumps(result, indent=2)
        except Exception as e:
            return json.dumps({"error": str(e)})

    async def get_berry_list(self, limit: int = 20, offset: int = 0) -> str:
        """
        Get a paginated list of berries.

        :param limit: Maximum number of results per page (default: 20)
        :param offset: Number of results to skip (default: 0)
        :return: JSON string containing paginated list of berries
        """
        import json
        try:
            result = await self._client.get_berry_list(limit=limit, offset=offset)
            return json.dumps(result, indent=2)
        except Exception as e:
            return json.dumps({"error": str(e)})

    # =========================================================================
    # Game Tools
    # =========================================================================

    async def get_generation(self, identifier: Union[str, int]) -> str:
        """
        Get detailed information about a generation.

        :param identifier: The ID or name of the generation
        :return: JSON string containing generation data
        """
        import json
        try:
            result = await self._client.get_generation(identifier)
            return json.dumps(result, indent=2)
        except Exception as e:
            return json.dumps({"error": str(e)})

    async def get_generation_list(self, limit: int = 20, offset: int = 0) -> str:
        """
        Get a paginated list of generations.

        :param limit: Maximum number of results per page (default: 20)
        :param offset: Number of results to skip (default: 0)
        :return: JSON string containing paginated list of generations
        """
        import json
        try:
            result = await self._client.get_generation_list(limit=limit, offset=offset)
            return json.dumps(result, indent=2)
        except Exception as e:
            return json.dumps({"error": str(e)})

    async def get_pokedex(self, identifier: Union[str, int]) -> str:
        """
        Get detailed information about a Pokédex.

        :param identifier: The ID or name of the Pokédex
        :return: JSON string containing Pokédex data
        """
        import json
        try:
            result = await self._client.get_pokedex(identifier)
            return json.dumps(result, indent=2)
        except Exception as e:
            return json.dumps({"error": str(e)})

    # =========================================================================
    # Location Tools
    # =========================================================================

    async def get_location(self, identifier: Union[str, int]) -> str:
        """
        Get detailed information about a location.

        :param identifier: The ID or name of the location
        :return: JSON string containing location data
        """
        import json
        try:
            result = await self._client.get_location(identifier)
            return json.dumps(result, indent=2)
        except Exception as e:
            return json.dumps({"error": str(e)})

    async def get_location_list(self, limit: int = 20, offset: int = 0) -> str:
        """
        Get a paginated list of locations.

        :param limit: Maximum number of results per page (default: 20)
        :param offset: Number of results to skip (default: 0)
        :return: JSON string containing paginated list of locations
        """
        import json
        try:
            result = await self._client.get_location_list(limit=limit, offset=offset)
            return json.dumps(result, indent=2)
        except Exception as e:
            return json.dumps({"error": str(e)})

    async def get_region(self, identifier: Union[str, int]) -> str:
        """
        Get detailed information about a region.

        :param identifier: The ID or name of the region
        :return: JSON string containing region data
        """
        import json
        try:
            result = await self._client.get_region(identifier)
            return json.dumps(result, indent=2)
        except Exception as e:
            return json.dumps({"error": str(e)})

    async def get_region_list(self, limit: int = 20, offset: int = 0) -> str:
        """
        Get a paginated list of regions.

        :param limit: Maximum number of results per page (default: 20)
        :param offset: Number of results to skip (default: 0)
        :return: JSON string containing paginated list of regions
        """
        import json
        try:
            result = await self._client.get_region_list(limit=limit, offset=offset)
            return json.dumps(result, indent=2)
        except Exception as e:
            return json.dumps({"error": str(e)})

    # =========================================================================
    # Evolution Tools
    # =========================================================================

    async def get_evolution_chain(self, identifier: int) -> str:
        """
        Get detailed information about an evolution chain.

        :param identifier: The ID of the evolution chain
        :return: JSON string containing evolution chain data
        """
        import json
        try:
            result = await self._client.get_evolution_chain(identifier)
            return json.dumps(result, indent=2)
        except Exception as e:
            return json.dumps({"error": str(e)})

    async def get_evolution_chain_list(self, limit: int = 20, offset: int = 0) -> str:
        """
        Get a paginated list of evolution chains.

        :param limit: Maximum number of results per page (default: 20)
        :param offset: Number of results to skip (default: 0)
        :return: JSON string containing paginated list of evolution chains
        """
        import json
        try:
            result = await self._client.get_evolution_chain_list(limit=limit, offset=offset)
            return json.dumps(result, indent=2)
        except Exception as e:
            return json.dumps({"error": str(e)})

    # =========================================================================
    # Nature Tools
    # =========================================================================

    async def get_nature(self, identifier: Union[str, int]) -> str:
        """
        Get detailed information about a nature.

        :param identifier: The ID or name of the nature
        :return: JSON string containing nature data
        """
        import json
        try:
            result = await self._client.get_nature(identifier)
            return json.dumps(result, indent=2)
        except Exception as e:
            return json.dumps({"error": str(e)})

    async def get_nature_list(self, limit: int = 20, offset: int = 0) -> str:
        """
        Get a paginated list of natures.

        :param limit: Maximum number of results per page (default: 20)
        :param offset: Number of results to skip (default: 0)
        :return: JSON string containing paginated list of natures
        """
        import json
        try:
            result = await self._client.get_nature_list(limit=limit, offset=offset)
            return json.dumps(result, indent=2)
        except Exception as e:
            return json.dumps({"error": str(e)})

    # =========================================================================
    # Stat Tools
    # =========================================================================

    async def get_stat(self, identifier: Union[str, int]) -> str:
        """
        Get detailed information about a Pokémon stat.

        :param identifier: The ID or name of the stat
        :return: JSON string containing stat data
        """
        import json
        try:
            result = await self._client.get_stat(identifier)
            return json.dumps(result, indent=2)
        except Exception as e:
            return json.dumps({"error": str(e)})

    async def get_stat_list(self, limit: int = 20, offset: int = 0) -> str:
        """
        Get a paginated list of stats.

        :param limit: Maximum number of results per page (default: 20)
        :param offset: Number of results to skip (default: 0)
        :return: JSON string containing paginated list of stats
        """
        import json
        try:
            result = await self._client.get_stat_list(limit=limit, offset=offset)
            return json.dumps(result, indent=2)
        except Exception as e:
            return json.dumps({"error": str(e)})

    # =========================================================================
    # Language Tools
    # =========================================================================

    async def get_language(self, identifier: Union[str, int]) -> str:
        """
        Get detailed information about a language.

        :param identifier: The ID or name of the language
        :return: JSON string containing language data
        """
        import json
        try:
            result = await self._client.get_language(identifier)
            return json.dumps(result, indent=2)
        except Exception as e:
            return json.dumps({"error": str(e)})

    async def get_language_list(self, limit: int = 20, offset: int = 0) -> str:
        """
        Get a paginated list of languages.

        :param limit: Maximum number of results per page (default: 20)
        :param offset: Number of results to skip (default: 0)
        :return: JSON string containing paginated list of languages
        """
        import json
        try:
            result = await self._client.get_language_list(limit=limit, offset=offset)
            return json.dumps(result, indent=2)
        except Exception as e:
            return json.dumps({"error": str(e)})


# =============================================================================
# Example Usage (for standalone testing)
# =============================================================================


async def main():
    # Example usage of the PokeAPI client
    print("PokeAPI Python Client - Example Usage")
    print("=" * 50)

    # Initialize the client
    async with PokeAPIClient() as client:
        # Get a Pokemon by name
        print("\n1. Getting Pokemon by name:")
        pikachu = await client.get_pokemon("pikachu")
        print(f"   Name: {pikachu['name']}")
        print(f"   Height: {pikachu['height']} decimetres")
        print(f"   Weight: {pikachu['weight']} hectograms")
        print(f"   Types: {[t['type']['name'] for t in pikachu['types']]}")
        print(f"   HP: {pikachu['stats'][0]['base_stat']}")
        print(f"   Attack: {pikachu['stats'][1]['base_stat']}")
        print(f"   Defense: {pikachu['stats'][2]['base_stat']}")

        # Get a Pokemon by ID
        print("\n2. Getting Pokemon by ID:")
        charizard = await client.get_pokemon(6)
        print(f"   Name: {charizard['name']}")
        print(f"   Sprite URL: {charizard['sprites']['front_default']}")

        # Get a list of Pokemon
        print("\n3. Getting list of Pokemon:")
        pokemon_list = await client.get_pokemon_list(limit=5)
        print(f"   Total Pokemon: {pokemon_list['count']}")
        print(f"   First 5:")
        for p in pokemon_list["results"]:
            print(f"      - {p['name']}")

        # Get an ability
        print("\n4. Getting an ability:")
        ability = await client.get_ability("static")
        print(f"   Name: {ability['name']}")
        print(f"   Effect: {ability['effect_entries'][0]['short_effect']}")

        # Get a move
        print("\n5. Getting a move:")
        move = await client.get_move("thunderbolt")
        print(f"   Name: {move['name']}")
        print(f"   Power: {move['power']}")
        print(f"   Type: {move['type']['name']}")
        print(f"   Accuracy: {move['accuracy']}%")

        # Get a type
        print("\n6. Getting type information:")
        electric_type = await client.get_type("electric")
        print(f"   Name: {electric_type['name']}")
        print(f"   Weak against:")
        for t in electric_type["damage_relations"]["double_damage_from"]:
            print(f"      - {t['name']}")
        print(f"   Strong against:")
        for t in electric_type["damage_relations"]["double_damage_to"]:
            print(f"      - {t['name']}")

        # Get a berry
        print("\n7. Getting a berry:")
        berry = await client.get_berry("cheri")
        print(f"   Name: {berry['name']}")
        print(f"   Growth time: {berry['growth_time']} hours")
        print(f"   Max harvest: {berry['max_harvest']}")

        # Get an item
        print("\n8. Getting an item:")
        item = await client.get_item("potion")
        print(f"   Name: {item['name']}")
        print(f"   Cost: {item['cost']}")

        # Get a generation
        print("\n9. Getting generation info:")
        gen1 = await client.get_generation("generation-i")
        print(f"   Name: {gen1['name']}")
        print(f"   Main region: {gen1['main_region']['name']}")
        print(f"   Pokemon species introduced: {len(gen1['pokemon_species'])}")

        # Get an evolution chain
        print("\n10. Getting evolution chain:")
        chain = await client.get_evolution_chain(1)
        print(f"    Base species: {chain['chain']['species']['name']}")
        if chain["chain"]["evolves_to"]:
            print(f"    Evolves to: {chain['chain']['evolves_to'][0]['species']['name']}")

        # Get Pokemon encounters
        print("\n11. Getting Pokemon encounter locations:")
        try:
            encounters = await client.get_pokemon_encounters("pikachu")
            print(f"    Found {len(encounters)} encounter locations")
            if encounters:
                print(f"    Example: {encounters[0]['location_area']['name']}")
        except Exception as e:
            print(f"    Error: {e}")

        # Cache info
        print(f"\n12. Cache info:")
        print(f"    Items in cache: {client.get_cache_size()}")
        print(f"    Cache stats: {client.get_cache_stats()}")

        # Test cache hit (second call should use cache)
        print(f"\n13. Testing cache (second call for Pikachu):")
        pikachu_cached = await client.get_pokemon("pikachu")
        print(f"    Name: {pikachu_cached['name']} (from cache)")

    print("\n" + "=" * 50)
    print("Example completed!")


if __name__ == "__main__":
    asyncio.run(main())
