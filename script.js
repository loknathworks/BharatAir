
// =====================================
// BHARATAIR - MAIN JAVASCRIPT
// =====================================


// HTML ELEMENTS

const cityInput = document.getElementById("cityInput");

const statusText = document.getElementById("status");

let forecastChart = null;


// =====================================
// CITY SEARCH
// =====================================

async function searchCity() {

    const city = cityInput.value.trim();

    if (!city) {
        statusText.textContent = "Please enter a city name.";
        return;
    }

    statusText.textContent = "Searching for " + city + "...";

    try {

        // GET CITY COORDINATES

        const geoURL =
            `https://geocoding-api.open-meteo.com/v1/search?name=${encodeURIComponent(city)}&count=10&language=en&format=json`;

        const geoResponse = await fetch(geoURL);

        if (!geoResponse.ok) {
            throw new Error("City search service unavailable.");
        }

        const geoData = await geoResponse.json();

        if (!geoData.results || geoData.results.length === 0) {
            throw new Error("City not found. Try another city.");
        }

        // Prefer an Indian result when available

        const location =
            geoData.results.find(place => place.country_code === "IN")
            || geoData.results[0];

        await loadAirQuality(location);

    }

    catch (error) {

        statusText.textContent = error.message;

        console.error(error);

    }

}


// =====================================
// GET AIR QUALITY DATA
// =====================================

async function loadAirQuality(location) {

    statusText.textContent =
        "Loading air quality information...";

    const latitude = location.latitude;
    const longitude = location.longitude;

    const url =
        `https://air-quality-api.open-meteo.com/v1/air-quality?latitude=${latitude}&longitude=${longitude}&current=pm2_5,pm10,carbon_monoxide,nitrogen_dioxide,ozone,sulphur_dioxide&hourly=pm2_5,pm10&forecast_days=5&timezone=auto`;

    const response = await fetch(url);

    if (!response.ok) {
        throw new Error("Air quality data could not be loaded.");
    }

    const data = await response.json();

    if (!data.current || !data.hourly) {
        throw new Error("Air quality data is incomplete.");
    }

    displayCurrentData(data.current);

    displayForecast(data.hourly, data.timezone);

    statusText.textContent =
        "Forecast model data loaded successfully.";

    document.getElementById("cityName").textContent =
        `${location.name}, ${location.admin1 || location.country}`;

    document.getElementById("updateTime").textContent =
        "Model time: " + data.current.time;

}


// =====================================
// DISPLAY CURRENT POLLUTANTS
// =====================================

function displayCurrentData(current) {

    const pm25 = current.pm2_5;

    document.getElementById("pm25").textContent =
        formatValue(pm25);

    document.getElementById("pm10").textContent =
        formatValue(current.pm10);

    document.getElementById("co").textContent =
        formatValue(current.carbon_monoxide);

    document.getElementById("no2").textContent =
        formatValue(current.nitrogen_dioxide);

    document.getElementById("ozone").textContent =
        formatValue(current.ozone);

    document.getElementById("so2").textContent =
        formatValue(current.sulphur_dioxide);


    // PM2.5 descriptive indicator

    const description = getPM25Level(pm25);

    document.getElementById("aqiStatus").textContent =
        description;


    // Visual indicator

    const barPosition = Number.isFinite(pm25)
        ? Math.min(100, Math.max(0, pm25 / 150 * 100))
        : 0;

    document.getElementById("barFill").style.left =
        barPosition + "%";

}


function formatValue(value) {

    if (!Number.isFinite(value)) {
        return "--";
    }

    return value.toFixed(2);

}


// =====================================
// PM2.5 DESCRIPTION
// =====================================

function getPM25Level(value) {

    if (!Number.isFinite(value)) {
        return "Data unavailable";
    }

    if (value <= 15) {
        return "Lower concentration";
    }

    if (value <= 35) {
        return "Moderate concentration";
    }

    if (value <= 55) {
        return "Elevated concentration";
    }

    return "High concentration";

}


// =====================================
// FIVE DAY FORECAST
// =====================================

function displayForecast(hourly, timezone) {

    const forecastGrid =
        document.getElementById("forecastGrid");

    forecastGrid.innerHTML = "";

    const dailyData = {};

    // GROUP HOURLY DATA BY DATE

    hourly.time.forEach((time, index) => {

        const date = time.split("T")[0];

        const pm25 = hourly.pm2_5[index];

        if (!Number.isFinite(pm25)) {
            return;
        }

        if (!dailyData[date]) {
            dailyData[date] = [];
        }

        dailyData[date].push(pm25);

    });


    const dates = Object.keys(dailyData).slice(0, 5);

    const chartLabels = [];
    const chartValues = [];


    // CREATE FORECAST CARDS

    dates.forEach(date => {

        const values = dailyData[date];

        const average =
            values.reduce((total, value) => total + value, 0)
            / values.length;

        const formattedDate = new Date(date + "T12:00:00")
            .toLocaleDateString("en-IN", {
                day: "numeric",
                month: "short"
            });


        const card = document.createElement("div");

        card.className = "forecast-card";


        const heading = document.createElement("h3");

        heading.textContent = formattedDate;


        const number = document.createElement("h2");

        number.textContent = average.toFixed(1);


        const unit = document.createElement("p");

        unit.textContent = "Average PM2.5 µg/m³";


        const level = document.createElement("p");

        level.textContent = getPM25Level(average);


        card.appendChild(heading);

        card.appendChild(number);

        card.appendChild(unit);

        card.appendChild(level);


        forecastGrid.appendChild(card);


        chartLabels.push(formattedDate);

        chartValues.push(Number(average.toFixed(2)));

    });


    if (dates.length === 0) {

        forecastGrid.textContent =
            "Forecast data unavailable.";

    }


    // UPDATE FORECAST CHART

    updateChart(chartLabels, chartValues);

}


// =====================================
// CHART.JS FORECAST GRAPH
// =====================================

function updateChart(labels, values) {

    const canvas =
        document.getElementById("forecastChart");

    if (!canvas || typeof Chart === "undefined") {
        console.error("Chart.js could not be loaded.");
        return;
    }

    if (forecastChart) {

        forecastChart.destroy();

    }

    forecastChart = new Chart(canvas, {

        type: "line",

        data: {

            labels: labels,

            datasets: [{

                label: "PM2.5 Concentration (µg/m³)",

                data: values,

                borderColor: "#39d6a4",

                backgroundColor: "rgba(57,214,164,0.15)",

                borderWidth: 3,

                fill: true,

                tension: 0.4,

                pointRadius: 5,

                pointBackgroundColor: "#39d6a4"

            }]

        },

        options: {

            responsive: true,

            maintainAspectRatio: true,

            plugins: {

                legend: {

                    labels: {

                        color: "#ffffff"

                    }

                }

            },

            scales: {

                x: {

                    ticks: {

                        color: "#b5c5bc"

                    },

                    grid: {

                        color: "rgba(255,255,255,0.05)"

                    }

                },

                y: {

                    beginAtZero: true,

                    title: {

                        display: true,

                        text: "PM2.5 (µg/m³)",

                        color: "#ffffff"

                    },

                    ticks: {

                        color: "#b5c5bc"

                    },

                    grid: {

                        color: "rgba(255,255,255,0.05)"

                    }

                }

            }

        }

    });

}


// =====================================
// CITY CARD SELECTION
// =====================================

function selectCity(city) {

    cityInput.value = city;

    searchCity();

    document.getElementById("dashboard")
        .scrollIntoView({
            behavior: "smooth"
        });

}


// =====================================
// ENTER KEY SEARCH
// =====================================

cityInput.addEventListener("keydown", function(event) {

    if (event.key === "Enter") {

        searchCity();

    }

});


// =====================================
// INITIAL MESSAGE
// =====================================

statusText.textContent =
    "Welcome to BharatAir. Search an Indian city to begin.";
