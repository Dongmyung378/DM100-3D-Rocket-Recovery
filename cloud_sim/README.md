# DM100-R v8.0 Free Cloud Custom-Environment 6DOF Simulator

Zero-cost live simulation backend powering the DM100-R Web 3D Explorer Custom Lab tab.
Runs the native ISO C++20 `_dm100_cpp` + MuJoCo 6DOF engine on free cloud CPUs with `$0` API cost.

## Endpoints

- `GET /` : Serves the static Three.js Web 3D Explorer (`docs/web/`)
- `GET /api/health` : Active C++20 backend and FSW ABI status
- `GET /api/presets` : Validated environment bounds and default mission presets
- `POST /api/simulate` : Executes a real 6DOF `DM100-R v7.0` flight with custom wind, sea state, pad slope, GPS blackout, and engine-out settings, returning a playable 3D replay JSON

## Free Deployment (Hugging Face Spaces — 2 vCPU / 16 GB RAM Free Forever)

1. Create a new **Docker** Space on Hugging Face (`SDK: Docker`, `Hardware: CPU basic - free`).
2. Push this repository (or point to `cloud_sim/Dockerfile` as `Dockerfile` at the Space root).
3. Copy the Space URL (`https://<user>-dm100-r-sim.hf.space`) into the Web 3D Explorer Custom Lab endpoint setting (or open the Space URL directly).

## Free Deployment (Google Cloud Run — Always-Free Tier)

```bash
gcloud run deploy dm100-r-sim \
  --source . \
  --dockerfile cloud_sim/Dockerfile \
  --region us-central1 \
  --allow-unauthenticated \
  --cpu 2 --memory 2Gi --max-instances 2
```
