# 2D Steady-State Heat Conduction Solver

**Solves the temperature field of a heated square plate in two independent ways, numerically and analytically, and measures how well they agree.**

Course project for ME 2202, Heat and Mass Transfer, Department of Mechanical Engineering, IIT Patna. Supervised by Dr. Mohd. Kaleem Khan.

![Temperature field](output_100.png)

## The problem

At steady state, with constant conductivity and no internal heat source, temperature follows Laplace's equation:

$$\frac{\partial^2 T}{\partial x^2} + \frac{\partial^2 T}{\partial y^2} = 0$$

Each of the four sides can have either a fixed temperature, or convection to a surrounding fluid:

$$-k\,\frac{\partial T}{\partial n} = h\,(T - T_\infty)$$

## Method

| | Numerical | Analytical |
|---|---|---|
| Approach | Finite differences on an m × m grid | Fourier series |
| Solution | Red-black successive over-relaxation (SOR) | Superposition of one series per side, up to 200 terms |
| Convective sides | Surface temperature from the grid Biot number, hΔx/k | Eigenvalues of the transcendental equation, found by bisection |
| Relaxation factor | ω = 2 / (1 + sin(π / (m + 1))) | – |

The app compares the two inside the plate and reports the root-mean-square error, plus a score relative to the range of boundary temperatures. That ω is the optimal value for fixed temperatures and an approximation when a side is convective.

It also logs each run, and fits a line to iterations and a cubic to runtime against grid size, to show how the cost grows.

## Architecture

```mermaid
flowchart LR
    U[React + Plotly<br/>heatmaps, point probe] -->|POST /api/calculate| A[FastAPI]
    A --> N[SOR solver<br/>PyTorch]
    A --> F[Fourier solver<br/>NumPy]
    N & F --> E[Error metrics]
    E --> U
    A -->|run log| D[(Supabase)]
    D -->|GET /api/regression| U
```

## Run it

You need Python 3.10, Node.js and a Supabase project; the backend does not start without the Supabase settings.

1. In Supabase, create a table `thermal_logs` with these columns: `id` (int8, primary key), `grid_size`, `t_top`, `t_bottom`, `t_left`, `t_right`, `time_taken`, `validation_score` (float8), `iterations` (int8) and `has_convective` (bool).

2. Get the code and create a `.env` file in the project folder:

   ```bash
   git clone https://github.com/ayushkumar9122006/HMT_heat_plate_project.git
   cd HMT_heat_plate_project
   ```

   ```env
   SUPABASE_URL=your-project-url
   SUPABASE_KEY=your-key
   ```

3. Start the backend:

   ```bash
   python -m venv venv && source venv/bin/activate
   pip install -r requirements.txt
   uvicorn main:app --reload
   ```

4. In a second terminal, start the frontend and open <http://localhost:5173>:

   ```bash
   cd frontend
   npm install
   echo "VITE_API_BASE_URL=http://localhost:8000" > .env
   npm run dev
   ```

Choose the grid size (5 to 200) and the four boundary conditions, then run the analysis. The probe gives the temperature at any point.

## Files

| Path | Contents |
|---|---|
| `main.py` | API and both solvers |
| `frontend/` | React interface |
| `app.py` | Streamlit version |
| `main.ipynb`, `model_training.ipynb`, `solver_runs.csv` | Notebooks and runtime data |

## Limitations

- Square plate, uniform conductivity, steady state only.
- The progress indicator is shared, so simultaneous users see each other's progress.
- There are no automated tests; the analytical solution is the check.

## Team

This is a team project, first developed in Saubhagya's `thermal-analysis-engine` repository. The development history is kept in the fork [HMT_FDF](https://github.com/ayushkumar9122006/HMT_FDF).

- **Saubhagya Ji Jaiswal** ([@SAUBHAGYA-207](https://github.com/SAUBHAGYA-207)): most of the commits, including the original solver, API, interface and database logging
- **Ayush Kumar** ([@ayushkumar9122006](https://github.com/ayushkumar9122006)): convective boundary conditions in the backend and interface
- [@abhichaurasia42-sys](https://github.com/abhichaurasia42-sys): contributor
