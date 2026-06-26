from typing import List, Optional, Dict
import json
import urllib.request
import urllib.parse


def search_wikidata(entity: str, limit: int = 5) -> List[Dict]:
    params = urllib.parse.urlencode({
        "action": "wbsearchentities",
        "search": entity,
        "language": "en",
        "format": "json",
        "limit": limit,
    })
    url = f"https://www.wikidata.org/w/api.php?{params}"
    try:
        with urllib.request.urlopen(url, timeout=10) as resp:
            data = json.loads(resp.read().decode())
        return data.get("search", [])
    except Exception:
        return []


def get_entity_description(entity_id: str) -> Optional[str]:
    params = urllib.parse.urlencode({
        "action": "wbgetentities",
        "ids": entity_id,
        "props": "descriptions",
        "languages": "en",
        "format": "json",
    })
    url = f"https://www.wikidata.org/w/api.php?{params}"
    try:
        with urllib.request.urlopen(url, timeout=10) as resp:
            data = json.loads(resp.read().decode())
        entity = data.get("entities", {}).get(entity_id, {})
        return entity.get("descriptions", {}).get("en", {}).get("value")
    except Exception:
        return None


def retrieve_knowledge_for_triplets(
    triplets: list,
    docs_per_entity: int = 20,
) -> str:
    documents = []
    seen_entities = set()
    for h, r, t in triplets:
        for entity in [h, t]:
            if entity in seen_entities:
                continue
            seen_entities.add(entity)
            results = search_wikidata(entity, limit=3)
            for res in results:
                eid = res.get("id")
                desc = res.get("description", "") or get_entity_description(eid) or ""
                label = res.get("label", entity)
                if desc:
                    documents.append(f"{label}: {desc}")
    return "\n".join(documents)
