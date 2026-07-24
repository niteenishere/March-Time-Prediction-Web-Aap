# Install plumber if missing
if (!require("plumber")) install.packages("plumber", repos="https://cloud.r-project.org")
library(plumber)
library(dplyr)
library(tidymodels)
library(embed)
library(xgboost)
library(ranger)
library(e1071)
library(gbm)
library(lightgbm)

# Load the saved recipe and models at startup
cat("Loading models and recipe...\n")
bayes_recipe <- readRDS("bayes_recipe.rds")
models_data <- readRDS("all_models.rds")
models <- models_data$models
best_model_name <- models_data$best

#* @apiTitle March Time Prediction API
#* @apiDescription API to predict military route march time based on simulation models

#* Enable CORS so the web frontend can call the API
#* @filter cors
cors <- function(req, res) {
  res$setHeader("Access-Control-Allow-Origin", "*")
  res$setHeader("Access-Control-Allow-Methods", "POST, GET, OPTIONS")
  res$setHeader("Access-Control-Allow-Headers", "Content-Type")
  
  if (req$REQUEST_METHOD == "OPTIONS") {
    res$status <- 200
    return(list())
  } else {
    plumber::forward()
  }
}

#* Predict the march time
#* @post /predict
#* @param distance Distance in km (numeric)
#* @param elevation Elevation gain in m (numeric)
#* @param packWeight Pack weight in kg (numeric)
#* @param terrain Terrain multiplier (1.0, 1.2, 1.5)
#* @param weather Weather condition ('Sunny', 'Rainy', 'Snowy')
#* @param windSpeed Wind speed in km/h (numeric)
#* @param groupSize Size of the group (numeric)
function(distance = 10, elevation = 100, packWeight = 25, terrain = 1.0, weather = 'Sunny', windSpeed = 5, groupSize = 25) {
  
  # Create a data frame from inputs
  new_data <- data.frame(
    Distance_km = as.numeric(distance),
    Elevation_Gain_m = as.numeric(elevation),
    Pack_Weight_kg = as.numeric(packWeight),
    Terrain_Multiplier = as.numeric(terrain),
    Weather = as.character(weather),
    Wind_Speed_kmh = as.numeric(windSpeed),
    Group_Size = as.numeric(groupSize)
  )
  
  # Preprocess the data using the saved Bayesian recipe
  encoded_data <- bake(bayes_recipe, new_data = new_data)
  new_mat <- as.matrix(encoded_data)
  
  predictions <- list()
  
  # 1. Linear Regression
  predictions[["Linear Regression"]] <- predict(models[["Linear Regression"]], newdata = encoded_data)
  
  # 2. Polynomial Regression
  predictions[["Polynomial Regression"]] <- predict(models[["Polynomial Regression"]], new_data = encoded_data)$.pred
  
  # 3. SVR
  predictions[["Support Vector Regression"]] <- predict(models[["Support Vector Regression"]], newdata = encoded_data)
  
  # 4. Random Forest
  predictions[["Random Forest"]] <- predict(models[["Random Forest"]], data = encoded_data)$predictions
  
  # 5. Gradient Boosting
  predictions[["Gradient Boosting"]] <- predict(models[["Gradient Boosting"]], newdata = encoded_data, n.trees = 150)
  
  # 6. XGBoost
  dnew_xgb <- xgb.DMatrix(data = new_mat)
  predictions[["XGBoost"]] <- predict(models[["XGBoost"]], newdata = dnew_xgb)
  
  # 7. LightGBM
  predictions[["LightGBM"]] <- predict(models[["LightGBM"]], new_mat)
  
  # Return JSON response
  list(
    predictions = predictions,
    best_model = best_model_name
  )
}
