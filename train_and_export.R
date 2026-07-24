# Install required packages if not already present
required_packages <- c("dplyr", "tidymodels", "embed", "ranger", "xgboost")
missing_packages <- required_packages[!(required_packages %in% installed.packages()[,"Package"])]
if (length(missing_packages) > 0) {
  install.packages(missing_packages, repos="https://cloud.r-project.org")
}

library(dplyr)
library(tidymodels)
library(embed)
library(ranger)
library(xgboost)

# 1. Data Generation (from existing script)
set.seed(42)
generate_military_march_data <- function(n_samples = 1000, seed = 42) {
  set.seed(seed)
  distance <- runif(n_samples, min = 5, max = 30) 
  elevation <- distance * runif(n_samples, min = 10, max = 60) 
  pack_weight <- rnorm(n_samples, mean = 25, sd = 5) 
  terrain <- sample(c(1.0, 1.2, 1.5), size = n_samples, replace = TRUE, prob = c(0.6, 0.3, 0.1))
  weather <- sample(c('Sunny', 'Rainy', 'Snowy'), size = n_samples, replace = TRUE, prob = c(0.6, 0.25, 0.15))
  wind_speed <- runif(n_samples, min = 0, max = 50) 
  group_size <- sample(c(12, 25, 32, 40, 80), size = n_samples, replace = TRUE, prob = c(0.2, 0.3, 0.2, 0.2, 0.1))
  
  slope <- (elevation / 1000) / distance
  base_speed <- 6 * exp(-3.5 * abs(slope + 0.05))
  weight_penalty <- 1 - (pack_weight * 0.01)
  
  weather_multiplier <- case_when(
    weather == 'Rainy' ~ 1.25,
    weather == 'Snowy' ~ 1.60,
    TRUE ~ 1.00
  )
  
  wind_penalty <- 1 - (0.002 * (wind_speed ^ 1.5))
  wind_penalty <- pmin(pmax(wind_penalty, 0.6), 1.0)
  
  group_multiplier <- 1.0 + (0.04 * log(group_size / 10.0))
  group_multiplier <- pmax(group_multiplier, 1.0)
  
  final_speed <- (base_speed * weight_penalty * wind_penalty) / (terrain * weather_multiplier * group_multiplier)
  final_speed <- pmax(final_speed, 0.5)
  
  operational_noise <- rnorm(n_samples, mean = 0, sd = 0.2)
  march_time <- (distance / final_speed) + operational_noise
  march_time <- pmax(march_time, 0.5)
  
  data.frame(
    Distance_km = round(distance, 2),
    Elevation_Gain_m = round(elevation, 0),
    Pack_Weight_kg = round(pack_weight, 1),
    Terrain_Multiplier = terrain,
    Weather = weather,
    Wind_Speed_kmh = round(wind_speed, 1),
    Group_Size = group_size,
    March_Time_Hours = round(march_time, 2)
  )
}

df_military <- generate_military_march_data(2000)

# 2. Train/Test Split
set.seed(42)
data_split <- initial_split(df_military, prop = 0.8)
train_data <- training(data_split)
test_data <- testing(data_split)

# 3. Target Encoding
bayes_encoding_recipe <- recipe(March_Time_Hours ~ ., data = train_data) %>%
  step_lencode_bayes(Weather, outcome = vars(March_Time_Hours))
prep_bayes_recipe <- prep(bayes_encoding_recipe, training = train_data)

# Save the recipe so we can use it in the API
saveRDS(prep_bayes_recipe, "bayes_recipe.rds")

X_train_encoded <- bake(prep_bayes_recipe, new_data = NULL)
X_test_encoded  <- bake(prep_bayes_recipe, new_data = test_data)

X_train_mat <- as.matrix(select(X_train_encoded, -March_Time_Hours))
y_train_vec <- X_train_encoded$March_Time_Hours
X_test_mat  <- as.matrix(select(X_test_encoded, -March_Time_Hours))
y_test_vec  <- X_test_encoded$March_Time_Hours

# 4. Train Models
print("Training Random Forest...")
fit_rf <- ranger(
  March_Time_Hours ~ ., 
  data = X_train_encoded, 
  num.trees = 150, 
  max.depth = 10, 
  seed = 42
)
pred_rf <- predict(fit_rf, data = X_test_encoded)$predictions
mae_rf <- mean(abs(y_test_vec - pred_rf))

print("Training XGBoost...")
dtrain_xgb <- xgb.DMatrix(data = X_train_mat, label = y_train_vec)
dtest_xgb  <- xgb.DMatrix(data = X_test_mat)

params_xgb <- list(
  objective = "reg:squarederror",
  learning_rate = 0.05,
  max_depth = 4,
  subsample = 0.8
)
fit_xgb <- xgb.train(params = params_xgb, data = dtrain_xgb, nrounds = 150, verbose = 0)
pred_xgb <- predict(fit_xgb, newdata = dtest_xgb)
mae_xgb <- mean(abs(y_test_vec - pred_xgb))

# 5. Dynamically Choose Best Model
cat("\nResults (MAE in Hours):\n")
cat(sprintf("Random Forest: %.4f\n", mae_rf))
cat(sprintf("XGBoost:       %.4f\n", mae_xgb))

best_model <- NULL
best_model_name <- ""
if (mae_xgb <= mae_rf) {
  cat("\nSelected XGBoost as the best model.\n")
  best_model <- fit_xgb
  best_model_name <- "xgboost"
} else {
  cat("\nSelected Random Forest as the best model.\n")
  best_model <- fit_rf
  best_model_name <- "ranger"
}

# 6. Export Best Model and Metadata
saveRDS(list(model = best_model, type = best_model_name), "best_model.rds")
cat("Successfully exported 'bayes_recipe.rds' and 'best_model.rds'\n")
