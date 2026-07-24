# Tactical Route March Predictor

This repository contains an interactive web application and R-based predictive models for estimating military march times based on terrain, load out, weather, and other factors.

## Project Structure
- `frontend/`: Contains the modern web stack UI (HTML, CSS, Vanilla JS)
- `train_and_export.R`: R script to train Random Forest and XGBoost, and export the best model.
- `api.R`: R Plumber API to serve predictions.
- `run_api.R`: Quick script to start the backend locally.

## Hosting for Free

### 1. Host the Frontend on GitHub Pages (Free)
Since the `frontend/` directory contains only static files (`index.html`, `style.css`, `app.js`), you can host it directly on GitHub Pages!

1. Push this code to a public GitHub repository.
2. Go to your repository settings on GitHub.
3. Navigate to **Pages** (on the left sidebar).
4. Under **Source**, select `main` branch, and select the `/root` or `/frontend` folder.
5. Save. Your site will be live within a few minutes!

*Note: The frontend currently includes a "Client-Side Fallback". If the R backend is not running, the JavaScript will automatically calculate the time using the exact same mathematical formulation from the simulation!*

### 2. Host the Backend on render.com (Free)
To use the Machine Learning models (XGBoost/Random Forest), you need to host the API.
1. Create a free account on [render.com](https://render.com).
2. Create a new **Web Service**.
3. Connect your GitHub repository.
4. Render supports Docker. You can add a `Dockerfile` that installs R, Plumber, and your required packages, and starts `run_api.R`.
5. Once deployed, copy the new URL and update the `API_URL` variable in `frontend/app.js` to point to your new live API!
