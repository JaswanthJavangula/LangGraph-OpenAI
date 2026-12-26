# langchain-openai-project

Local workspace package, distinct from the third-party `langchain` library.
Its Python module is `langchain_openai_project`.

Run its generated entry point from the repository root:

```bash
uv run --package langchain-openai-project langchain-openai-project
```

`GeoCodedWeatherAgentTool.py` uses Open-Meteo for city geocoding, then the
free, keyless wttr.in API for weather at those coordinates (`format=j1`).
It returns wttr.in's JSON response, with current weather in `current_condition`.
Both weather-tool requests use plain HTTP to avoid local SSL certificate errors.
City names, coordinates, and responses are unencrypted and can be intercepted or
modified in transit. The OpenAI client still uses HTTPS.