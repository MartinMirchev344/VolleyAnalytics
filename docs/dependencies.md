# Dependency decisions

The initial environment targets Python 3.11 on Windows x64. Exact resolved versions
belong in `requirements-lock.txt` after installation and verification. The lock
describes the core tools, not an approved model checkpoint.

| Dependency | License / source | Decision |
|---|---|---|
| Python | PSF; https://docs.python.org/3/license.html | Local runtime |
| uv | MIT or Apache-2.0; https://docs.astral.sh/uv/reference/policies/license/ | Environment bootstrap only |
| NumPy | BSD-3-Clause; https://numpy.org/doc/stable/license.html | Geometry and arrays |
| OpenCV | Apache-2.0 for current OpenCV; https://opencv.org/license/ | Video, polygon geometry, manual calibration |
| SQLAlchemy | MIT; https://www.sqlalchemy.org/download.html | Synchronous PostgreSQL access |
| Alembic | MIT; https://github.com/sqlalchemy/alembic/blob/main/LICENSE | Schema migrations |
| psycopg | LGPL-3.0; https://www.psycopg.org/license/ | PostgreSQL driver; binary distribution includes additional notices |
| PyYAML | MIT; https://github.com/yaml/pyyaml/blob/main/LICENSE | Experiment configuration |
| pytest | MIT; https://docs.pytest.org/en/stable/license.html | Tests |
| Ruff | MIT; https://github.com/astral-sh/ruff/blob/main/LICENSE | Formatting and static checks |
| PyTorch | BSD-style; https://github.com/pytorch/pytorch/blob/main/LICENSE | Optional GPU diagnostic; separate installation |
| PostgreSQL | PostgreSQL License; https://www.postgresql.org/about/licence/ | Portable local instance / Compose |
| Ultralytics | AGPL-3.0 / Enterprise; https://www.ultralytics.com/license | Accepted under AGPL-3.0 for the MVP; pinned in `requirements-models.txt`, excluded from core installation |
| ultralytics-thop | AGPL-3.0; https://github.com/ultralytics/thop | Ultralytics dependency |
| lap | BSD-2-Clause; https://github.com/gatagat/lap | Linear assignment for ByteTrack |
| matplotlib, polars, psutil, requests | Matplotlib License / MIT / BSD-3-Clause / Apache-2.0 | Ultralytics dependencies |
| FastAPI, Pydantic | MIT; https://github.com/fastapi/fastapi/blob/master/LICENSE | Web app API and its typed response shapes |
| Starlette, Uvicorn | BSD-3-Clause; https://github.com/encode/starlette/blob/master/LICENSE.md | Web framework under FastAPI; local server |
| anyio, h11, click, idna, annotated-doc, annotated-types, typing-inspection, opentelemetry-api | MIT / BSD-3-Clause / Apache-2.0 (opentelemetry-api) | FastAPI and Uvicorn dependencies |
| httpx2, httpcore2, truststore | BSD-3-Clause / MIT | Test client for the API (development only) |
| Node.js 26 LTS | MIT; https://github.com/nodejs/node/blob/main/LICENSE | Builds and tests the interface; portable under `.tools/node/` |
| React, React Router, TanStack Query | MIT | Interface, its pages and its API data |
| Mantine (core, hooks, notifications) | MIT; https://github.com/mantinedev/mantine/blob/master/LICENSE | Interface components |
| Vite, @vitejs/plugin-react, PostCSS | MIT | Interface build |
| TypeScript, Playwright | Apache-2.0 | Type checks; end-to-end tests in the installed Microsoft Edge |
| Vitest, Testing Library, jsdom, ESLint, typescript-eslint, openapi-typescript | MIT | Interface checks and the types generated from the API |

Do not assume a library license grants rights to its pretrained weights or datasets.
Before distribution, review installed wheel notices and bundled/transitive libraries
(particularly OpenCV video codecs and psycopg binary libraries). This table is an
engineering inventory, not clearance for a future proprietary product. No project
license has been selected.
