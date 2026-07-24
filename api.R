# Install plumber if missing
if (!require("plumber")) install.packages("plumber", repos="https://cloud.r-project.org")
library(plumber)
library(dplyr)
library(tidymodels)
library(embed)
library(xgboost)
library(ranger)

# Load the saved recipe and best model at startup
cat("Loading model and recipe...\n")
bayes_recipe <- readRDS("bayes_recipe.rds")
best_model_data <- readRDS("best_model.rds")
model <- best_model_data$model
model_type <- best_model_data$type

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
  
  # Generate prediction based on the selected model architecture
  pred_hours <- 0
  
  if (model_type == "xgboost") {
    new_mat <- as.matrix(encoded_data)
    dnew_xgb <- xgb.DMatrix(data = new_mat)
    pred_hours <- predict(model, newdata = dnew_xgb)
  } else if (model_type == "ranger") {
    pred_hours <- predict(model, data = encoded_data)$predictions
  }
  
  # Return JSON response
  list(
    predicted_time_hours = round(pred_hours, 2),
    model_used = model_type
  )
}
