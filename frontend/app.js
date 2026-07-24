document.addEventListener('DOMContentLoaded', () => {
    const form = document.getElementById('prediction-form');
    const predictBtn = document.getElementById('predict-btn');
    const resultTime = document.getElementById('result-time');
    const resultSpeed = document.getElementById('result-speed');
    const resultDifficulty = document.getElementById('result-difficulty');
    const modelNote = document.getElementById('model-note');
    
    const allModelsCard = document.getElementById('all-models-card');
    const modelsList = document.getElementById('models-list');

    // API URL - Change this to your deployed API url (e.g., render.com url) once deployed
    const API_URL = 'http://127.0.0.1:8000/predict';

    form.addEventListener('submit', async (e) => {
        e.preventDefault();
        
        // UI Loading state
        predictBtn.classList.add('loading');
        predictBtn.disabled = true;

        const formData = new FormData(form);
        const data = {
            distance: parseFloat(formData.get('distance')),
            elevation: parseFloat(formData.get('elevation')),
            packWeight: parseFloat(formData.get('packWeight')),
            weather: formData.get('weather'),
            windSpeed: parseFloat(formData.get('windSpeed')),
            terrain: parseFloat(formData.get('terrain')),
            groupSize: parseFloat(formData.get('groupSize'))
        };

        try {
            // Attempt to fetch from the R Plumber API
            const response = await fetch(API_URL, {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json',
                },
                body: JSON.stringify(data)
            });

            if (!response.ok) throw new Error('API Error');

            const result = await response.json();
            
            // Assuming API returns { predictions: { "Random Forest": 5.2, ... }, best_model: "XGBoost" }
            const bestTime = result.predictions[result.best_model];
            displayBestResult(bestTime, data.distance, `Best Model Selected: ${result.best_model.toUpperCase()}`);
            displayAllModels(result.predictions, result.best_model);

        } catch (error) {
            console.log('API not available, using client-side mathematical fallback.', error);
            // Fallback to JS calculation if API is offline
            const fallbackTime = calculateFallbackTime(data);
            displayBestResult(fallbackTime, data.distance, '* Using internal mathematical model fallback (API offline)');
            allModelsCard.style.display = 'none'; // Hide all models if API is offline
        } finally {
            predictBtn.classList.remove('loading');
            predictBtn.disabled = false;
        }
    });

    function formatTime(hoursDec) {
        const hours = Math.floor(hoursDec);
        const minutes = Math.round((hoursDec - hours) * 60);
        return `${hours}:${minutes.toString().padStart(2, '0')}`;
    }

    function displayBestResult(hoursDec, distance, noteText) {
        const formattedTime = formatTime(hoursDec);
        
        // Calculate average speed
        const speed = (distance / hoursDec).toFixed(1);

        // Determine difficulty
        let difficulty = 'EASY';
        let color = '#10b981'; // green
        
        if (speed < 2.5 || hoursDec > 8) {
            difficulty = 'HARD';
            color = '#ef4444'; // red
        } else if (speed < 4.0 || hoursDec > 4) {
            difficulty = 'MODERATE';
            color = '#f59e0b'; // orange
        }

        // Animate changes
        const container = document.querySelector('.time-container');
        container.style.transform = 'scale(0.95)';
        
        setTimeout(() => {
            resultTime.textContent = formattedTime;
            resultTime.style.color = color;
            container.style.borderColor = color;
            container.style.boxShadow = `0 0 30px ${color}40 inset`;
            
            resultSpeed.textContent = `${speed} km/h`;
            resultDifficulty.textContent = difficulty;
            resultDifficulty.style.color = color;
            
            modelNote.textContent = noteText;
            
            container.style.transform = 'scale(1)';
        }, 300);
    }

    function displayAllModels(predictions, bestModelName) {
        modelsList.innerHTML = '';
        allModelsCard.style.display = 'block';

        // Sort predictions for nice display, maybe by time or just alphabetical. Let's do alphabetical.
        const modelNames = Object.keys(predictions).sort();

        modelNames.forEach(model => {
            const timeDec = predictions[model];
            const isBest = model === bestModelName;
            
            const li = document.createElement('li');
            if (isBest) li.classList.add('best-model');

            const nameDiv = document.createElement('div');
            nameDiv.className = 'model-name';
            nameDiv.textContent = model;
            
            if (isBest) {
                const badge = document.createElement('span');
                badge.className = 'best-badge';
                badge.textContent = 'BEST';
                nameDiv.appendChild(badge);
            }

            const timeDiv = document.createElement('div');
            timeDiv.className = 'model-time';
            timeDiv.textContent = formatTime(timeDec) + ' h';

            li.appendChild(nameDiv);
            li.appendChild(timeDiv);
            modelsList.appendChild(li);
        });
    }

    // Mathematical fallback matching the R simulation logic exactly
    function calculateFallbackTime(d) {
        const slope = (d.elevation / 1000) / d.distance;
        let base_speed = 6 * Math.exp(-3.5 * Math.abs(slope + 0.05));
        
        let weight_penalty = 1 - (d.packWeight * 0.01);
        
        let weather_multiplier = 1.0;
        if (d.weather === 'Rainy') weather_multiplier = 1.25;
        if (d.weather === 'Snowy') weather_multiplier = 1.60;
        
        let wind_penalty = 1 - (0.002 * Math.pow(d.windSpeed, 1.5));
        wind_penalty = Math.min(Math.max(wind_penalty, 0.6), 1.0);
        
        let group_multiplier = 1.0 + (0.04 * Math.log(d.groupSize / 10.0));
        group_multiplier = Math.max(group_multiplier, 1.0);
        
        let final_speed = (base_speed * weight_penalty * wind_penalty) / (d.terrain * weather_multiplier * group_multiplier);
        final_speed = Math.max(final_speed, 0.5);
        
        let march_time = d.distance / final_speed;
        return Math.max(march_time, 0.5);
    }
});
