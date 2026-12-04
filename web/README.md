# TransitLens frontend (web/)

Same design as the prototype; every number on every page now comes from the FastAPI backend
(`src/transitlens/service/`).

Run from the repository root:

    pip install fastapi uvicorn httpx
    python scripts\serve.py        # then open http://127.0.0.1:8000

- `js/data.js`   API calls (`TL.api`) and adapters from backend JSON to what the pages use.
- `js/app.js`    router and pages. Warp polls the job; Analysis reads the finished report.
- `js/charts.js` light curve, fold and gauge drawn from the arrays the API returns.

Endpoints used: `/api/model`, `/api/toi`, `POST /api/analyses`, `GET /api/analyses/{id}`,
`/api/analyses/{id}/report?print=1`.

Deviations from the prototype: the Upload page is gone (the pipeline takes a TIC ID only), the
"star name" search mode is gone (the catalogue has no names), and path 03 on Home now opens the
TIC ID search. Planet pictures stay illustrations coloured from the radius estimated from depth.
