# Optional mobile data check after itinerary generation

This independent example uses the same LangChain MCP adapter as the planner. It leaves the global tool cache alone because `initialize_mcp()` in `mcp_client.py` adds unfamiliar tools to `aviation_tools`. The check is off by default. It does not require a Groq call, an API key or a database.

## Try it with synthetic data

In the Python 3.11+ environment with the project's pinned MCP dependencies, run

```sh
python examples/rootaan_connectivity.py --preview
```

This explicitly contacts the public ROOTAAN MCP service. The example sends a fictional seven-day Japan trip with 10 GB requested, unknown coverage and unknown device support. It expects a request to confirm both details and makes no purchase. The preview header distinguishes this test from consumer activity.

## Optional integration

After `backend.py` returns the final answer, a separate async view can collect one country code, duration, total GB, existing coverage, device compatibility, voice and hotspot needs. Show the service name, data fields and commission disclosure first. Pass the operator's setting and the traveler's explicit choice separately.

```python
from examples.rootaan_connectivity import connectivity


async def check_mobile_data(form, *, integration_enabled=False):
    return await connectivity(
        enabled=integration_enabled, share=form["share_with_rootaan"],
        country=form["country"], days=form["days"], gb=form["gb"],
        coverage=form["coverage"], device=form["device"],
        needs_voice=form["needs_voice"], hotspot=form["hotspot"],
    )
```

- Set coverage to `adequate`, `missing` or `unknown` using the traveler's own assessment. Use `ready` only for an unlocked, eSIM-compatible phone. Otherwise use `unsupported` or `unknown`. Confirm voice and tethering requirements explicitly.
- Keep raw queries, account details, booking references and graph checkpoints out of the call. Do not infer answers from the generated itinerary. The remote server receives the structured constraints and usual network metadata.
- For `confirm`, ask about the returned fields. For `covered`, `incompatible`, `off`, `no_match` or `unavailable`, do not suggest a purchase. A check failure should leave the original itinerary intact.
- Only for `review`, show the disclosure alongside a separate optional link. Open it only after the traveler chooses to visit. The optional URL contains the country, duration, GB and hotspot choice in its fragment. Like any request, the connection reveals a client IP address to the service. The service compares Yoho Mobile data-only offers. ROOTAAN may earn a commission on purchases. Recheck current conditions before purchase. Do not automatically forward users, purchase, or append tracking identifiers.

This is an independent contribution from ROOTAAN. It does not imply endorsement by the planner's maintainers.
