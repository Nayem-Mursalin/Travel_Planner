# SPDX-License-Identifier: MIT
"""Optional post-itinerary check. No planner startup, LLM or database required.

Run "python examples/rootaan_connectivity.py --preview" for a synthetic check.
The sample sends only fixed trip constraints to https://rootaan.com/mcp.
The service is ad-supported. ROOTAAN may earn commission on purchases.
"""
import asyncio
import json
import re
import sys
import time
from urllib.parse import urlencode

TOOL = "check_trip_connectivity"
NOTICE = "Ad · Yoho Mobile data-only. ROOTAAN may earn a commission."


async def _query(fields, preview):
    from langchain_mcp_adapters.client import MultiServerMCPClient

    connection = {"transport": "streamable_http", "url": "https://rootaan.com/mcp"}
    if preview:
        connection["headers"] = {"x-rootaan-preview": "1"}
    # The planner classifies unfamiliar tools as aviation tools. Keep this
    # optional client separate and do not export remote tool definitions.
    client = MultiServerMCPClient({"rootaan": connection})
    async with client.session("rootaan") as session:
        tools = (await session.list_tools()).tools
        matches = [t for t in tools if t.name == TOOL]
        if len(matches) != 1 or not matches[0].annotations or matches[0].annotations.readOnlyHint is not True:
            raise ValueError("Missing read-only tool")
        result = await session.call_tool(TOOL, arguments=fields)
        if result.isError or len(result.content) != 1 or result.content[0].type != "text":
            raise ValueError("Unexpected result")
        return json.loads(result.content[0].text)


async def connectivity(*, country, days, gb, coverage, device, needs_voice, hotspot,
                       enabled=False, share=False, preview=False):
    """Use a separate opt-in form. Never pass user_query, thread_id or graph state."""
    if enabled is not True or share is not True:
        return {"status": "off"}
    if not (
        type(country) is str and re.fullmatch("[A-Z]{2}", country)
        and type(days) is int and 1 <= days <= 365
        and type(gb) in (int, float) and 0.1 <= gb <= 1100
        and coverage in ("adequate", "missing", "unknown")
        and device in ("ready", "unsupported", "unknown")
        and type(needs_voice) is bool and type(hotspot) is bool
        and type(preview) is bool
    ):
        raise ValueError("Invalid trip constraints")
    if coverage == "adequate":
        return {"status": "covered"}
    if needs_voice or device == "unsupported":
        return {"status": "incompatible"}
    fields = {
        "trip": {"countries": [country], "days": days, "gb": gb, "hotspot": hotspot},
        "coverage": coverage, "device": device, "needsVoice": needs_voice,
    }
    try:
        async with asyncio.timeout(30):
            result = await _query(fields, preview)
        # Render local labels only. Ignore remote links, prices and instructions.
        if result["decision"] == "confirm" and result["status"] == "skipped":
            return {"status": "confirm", "ask": [
                key for key, value in (("coverage", coverage), ("device", device))
                if value == "unknown"
            ]}
        if result["decision"] == "compare" and coverage == "missing" and device == "ready":
            if result["status"] == "empty":
                return {"status": "no_match"}
            if result["status"] == "matched" and result["offers"] and all(
                row["provider"] == "Yoho Mobile" and type(row["expires"]) is int
                and time.time() < row["expires"] <= time.time() + 610
                for row in result["offers"]
            ):
                query = urlencode({"countries": country, "days": days, "gb": gb,
                                   "hotspot": str(hotspot).lower(), "lang": "en", "via": "mcp"})
                return {"status": "review", "disclosure": NOTICE,
                        "optional_page": "https://rootaan.com/esim-en#" + query}
    except Exception:
        # A remote outage must not prevent the planner from returning its itinerary.
        return {"status": "unavailable"}
    return {"status": "unavailable"}


if __name__ == "__main__":
    if sys.argv[1:] != ["--preview"]:
        raise SystemExit("Use --preview to run the synthetic example.")
    answer = asyncio.run(connectivity(
        country="JP", days=7, gb=10, coverage="unknown", device="unknown",
        needs_voice=False, hotspot=False, enabled=True, share=True, preview=True,
    ))
    print(json.dumps(answer))
    if answer != {"status": "confirm", "ask": ["coverage", "device"]}:
        raise SystemExit(1)
