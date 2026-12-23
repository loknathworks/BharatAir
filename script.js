"use strict";

/* ==========================================================================
   Bharat AI — public web dashboard
   Live data: Open-Meteo Air Quality API (CAMS-based model/reanalysis data).
   The calculated AQI follows CPCB-style averaging windows and breakpoints,
   but it is not an official CPCB/SPCB bulletin.
   ========================================================================== */

const CITIES = Object.freeze({
    Delhi: { latitude: 28.6139, longitude: 77.2090, state: "Delhi" },
    Mumbai: { latitude: 19.0760, longitude: 72.8777, state: "Maharashtra" },
    Kolkata: { latitude: 22.5726, longitude: 88.3639, state: "West Bengal" },
    Chennai: { latitude: 13.0827, longitude: 80.2707, state: "Tamil Nadu" },
    Bengaluru: { latitude: 12.9716, longitude: 77.5946, state: "Karnataka" },
    Hyderabad: { latitude: 17.3850, longitude: 78.4867, state: "Telangana" },
    Pune: { latitude: 18.5204, longitude: 73.8567, state: "Maharashtra" },
    Ahmedabad: { latitude: 23.0225, longitude: 72.5714, state: "Gujarat" },
    Jaipur: { latitude: 26.9124, longitude: 75.7873, state: "Rajasthan" },
    Lucknow: { latitude: 26.8467, longitude: 80.9462, state: "Uttar Pradesh" },
    Bhopal: { latitude: 23.2599, longitude: 77.4126, state: "Madhya Pradesh" },
    Indore: { latitude: 22.7196, longitude: 75.8577, state: "Madhya Pradesh" }
});

const DEFAULT_CITY = "Indore";
const AQI_MAX = 500;

// CPCB-style breakpoints: [concentration low, concentration high, AQI low, AQI high]
// PM2.5, PM10, NO2 and SO2 use 24-hour averages. CO (mg/m3) and O3 use 8-hour averages.
const POLLUTANTS = Object.freeze([
    {
        id: "pm25",
        key: "pm2_5",
        label: "PM2.5",
        window: 24,
        minCount: 18,
        scale: 1,
        unit: "µg/m³",
        aqiUnit: "µg/m³",
        breakpoints: [
            [0, 30, 0, 50], [30, 60, 51, 100], [60, 90, 101, 200],
            [90, 120, 201, 300], [120, 250, 301, 400], [250, 1000, 401, 500]
        ]
    },
    {
        id: "pm10",
        key: "pm10",
        label: "PM10",
        window: 24,
        minCount: 18,
        scale: 1,
        unit: "µg/m³",
        aqiUnit: "µg/m³",
        breakpoints: [
            [0, 50, 0, 50], [50, 100, 51, 100], [100, 250, 101, 200],
            [250, 350, 201, 300], [350, 430, 301, 400], [430, 2000, 401, 500]
        ]
    },
    {
        id: "no2",
        key: "nitrogen_dioxide",
        label: "NO2",
        window: 24,
        minCount: 18,
        scale: 1,
        unit: "µg/m³",
        aqiUnit: "µg/m³",
        breakpoints: [
            [0, 40, 0, 50], [40, 80, 51, 100], [80, 180, 101, 200],
            [180, 280, 201, 300], [280, 400, 301, 400], [400, 2000, 401, 500]
        ]
    },
    {
        id: "so2",
        key: "sulphur_dioxide",
        label: "SO2",
        window: 24,
        minCount: 18,
        scale: 1,
        unit: "µg/m³",
        aqiUnit: "µg/m³",
        breakpoints: [
            [0, 40, 0, 50], [40, 80, 51, 100], [80, 380, 101, 200],
            [380, 800, 201, 300], [800, 1600, 301, 400], [1600, 4000, 401, 500]
        ]
    },
    {
        id: "co",
        key: "carbon_monoxide",
        label: "CO",
        window: 8,
        minCount: 6,
        scale: 0.001, // Open-Meteo returns CO in µg/m³; CPCB breakpoints use mg/m³
        unit: "µg/m³",
        aqiUnit: "mg/m³",
        breakpoints: [
            [0, 1, 0, 50], [1, 2, 51, 100], [2, 10, 101, 200],
            [10, 17, 201, 300], [17, 34, 301, 400], [34, 100, 401, 500]
        ]
    },
    {
        id: "o3",
        key: "ozone",
        label: "O3",
        window: 8,
        minCount: 6,
        scale: 1,
        unit: "µg/m³",
        aqiUnit: "µg/m³",
        breakpoints: [
            [0, 50, 0, 50], [50, 100, 51, 100], [100, 168, 101, 200],
            [168, 208, 201, 300], [208, 748, 301, 400], [748, 2000, 401, 500]
        ]
    }
]);

const CATEGORY_COPY = Object.freeze({
    Good: {
        color: "#22c55e",
        hero: "Air quality is good. It is a comfortable day to be active outdoors.",
        title: "A good day to get outside",
        text: "Air quality is good. Enjoy normal outdoor activities, and keep windows open for fresh air when it is convenient."
    },
    Satisfactory: {
        color: "#84cc16",
        hero: "Air quality is satisfactory, with only minor concern for very sensitive people.",
        title: "Mostly comfortable for most people",
        text: "Air quality is satisfactory. Unusually sensitive people may notice mild effects and can consider shorter or lighter outdoor exertion."
    },
    Moderate: {
        color: "#facc15",
        hero: "Air quality is moderate. Sensitive groups should ease up on long outdoor activity.",
        title: "Sensitive groups should take it easier",
        text: "Children, older adults, and people with heart or lung conditions should reduce prolonged or heavy outdoor exertion. Others can usually continue normal activity."
    },
    Poor: {
        color: "#fb923c",
        hero: "Air quality is poor. Cut back on long or intense outdoor activity.",
        title: "Reduce prolonged outdoor exertion",
        text: "Limit long or heavy outdoor activity, especially for children, older adults, and anyone with a heart or lung condition. Keep windows closed during smoky or dusty hours."
    },
    "Very Poor": {
        color: "#ef4444",
        hero: "Air quality is very poor. Keep outdoor time short and follow health advice.",
        title: "Limit outdoor exposure",
        text: "Avoid strenuous outdoor activity and keep outdoor time short. Use a well-fitted mask if you must go outside, and follow advice from local health professionals."
    },
    Severe: {
        color: "#dc2626",
        hero: "Air quality is severe. Stay indoors where possible and follow official guidance.",
        title: "Stay indoors where possible",
        text: "Avoid outdoor activity and keep windows and doors closed. Follow guidance from local authorities and health professionals, especially if breathing feels difficult."
    }
});

const state = {
    requestId: 0,
    lastQuery: DEFAULT_CITY,
    currentLocation: { name: DEFAULT_CITY, admin1: CITIES[DEFAULT_CITY].state, ...CITIES[DEFAULT_CITY] },
    forecastChart: null,
    hasRendered: false
};

const $ = (id) => document.getElementById(id);

/* --------------------------------------------------------------------------
   Small formatting helpers
   -------------------------------------------------------------------------- */

function formatNumber(value, digits = 0) {
    if (!Number.isFinite(value)) return "--";
    return new Intl.NumberFormat("en-IN", {
        minimumFractionDigits: digits,
        maximumFractionDigits: digits
    }).format(value);
}

function formatConcentration(value) {
    if (!Number.isFinite(value)) return "--";
    return new Intl.NumberFormat("en-IN", { maximumFractionDigits: 1 }).format(value);
}

function formatApiTime(iso, compact = false) {
    if (!iso) return "--";
    const [datePart, timePart = ""] = String(iso).split("T");
    const [year, month, day] = datePart.split("-").map(Number);
    const [hourRaw, minute = "00"] = timePart.split(":");
    const hour = Number(hourRaw);
    if (!year || !month || !day || Number.isNaN(hour)) return String(iso);

    const monthNames = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
    const hour12 = hour % 12 === 0 ? 12 : hour % 12;
    const suffix = hour < 12 ? "am" : "pm";
    if (compact) {
        return `${day} ${monthNames[month - 1]}, ${hour12}:${minute} ${suffix}`;
    }
    return `${day} ${monthNames[month - 1]} ${year}, ${hour12}:${minute} ${suffix}`;
}

function formatForecastDate(dateString) {
    const date = new Date(`${dateString}T12:00:00`);
    if (Number.isNaN(date.getTime())) return dateString;
    return date.toLocaleDateString("en-IN", { day: "numeric", month: "short" });
}

function weekdayShort(dateString) {
    const date = new Date(`${dateString}T12:00:00`);
    if (Number.isNaN(date.getTime())) return "";
    return date.toLocaleDateString("en-IN", { weekday: "short" });
}

function escapeHtml(value) {
    return String(value)
        .replace(/&/g, "&amp;")
        .replace(/</g, "&lt;")
        .replace(/>/g, "&gt;")
        .replace(/"/g, "&quot;")
        .replace(/'/g, "&#039;");
}

function hexToRgba(hex, alpha) {
    const cleaned = hex.replace("#", "");
    const value = cleaned.length === 3
        ? cleaned.split("").map((char) => char + char).join("")
        : cleaned;
    const number = Number.parseInt(value, 16);
    const red = (number >> 16) & 255;
    const green = (number >> 8) & 255;
    const blue = number & 255;
    return `rgba(${red}, ${green}, ${blue}, ${alpha})`;
}

/* --------------------------------------------------------------------------
   CPCB-style AQI calculation
   -------------------------------------------------------------------------- */

function getAqiCategory(aqi) {
    if (!Number.isFinite(aqi)) return { name: "No data", color: "#64748b" };
    if (aqi <= 50) return { name: "Good", color: CATEGORY_COPY.Good.color };
    if (aqi <= 100) return { name: "Satisfactory", color: CATEGORY_COPY.Satisfactory.color };
    if (aqi <= 200) return { name: "Moderate", color: CATEGORY_COPY.Moderate.color };
    if (aqi <= 300) return { name: "Poor", color: CATEGORY_COPY.Poor.color };
    if (aqi <= 400) return { name: "Very Poor", color: CATEGORY_COPY["Very Poor"].color };
    return { name: "Severe", color: CATEGORY_COPY.Severe.color };
}

function getPm25Level(value) {
    if (!Number.isFinite(value)) return "Unavailable";
    if (value <= 15) return "Lower";
    if (value <= 35) return "Moderate";
    if (value <= 55) return "Elevated";
    return "High";
}

function computeSubIndex(value, breakpoints) {
    if (!Number.isFinite(value) || value < 0) return null;
    for (const [cLow, cHigh, iLow, iHigh] of breakpoints) {
        if (value <= cHigh) {
            const index = iLow + ((iHigh - iLow) / (cHigh - cLow)) * (value - cLow);
            return Math.round(Math.max(0, Math.min(AQI_MAX, index)));
        }
    }
    return AQI_MAX;
}

function trailingAverage(values, endIndex, windowSize, minCount) {
    if (!Array.isArray(values) || endIndex < 0) return null;
    const start = Math.max(0, endIndex - windowSize + 1);
    const valid = [];
    for (let index = start; index <= endIndex; index += 1) {
        const value = values[index];
        if (Number.isFinite(value)) valid.push(value);
    }
    if (valid.length < minCount) return null;
    return valid.reduce((total, value) => total + value, 0) / valid.length;
}

function computeAqiBreakdown(hourly, endIndex) {
    const items = [];

    for (const pollutant of POLLUTANTS) {
        const average = trailingAverage(hourly[pollutant.key], endIndex, pollutant.window, pollutant.minCount);
        const averageInAqiUnit = average === null ? null : average * pollutant.scale;
        const subIndex = averageInAqiUnit === null ? null : computeSubIndex(averageInAqiUnit, pollutant.breakpoints);
        items.push({ ...pollutant, average, averageInAqiUnit, subIndex });
    }

    const validItems = items.filter((item) => Number.isFinite(item.subIndex));
    let dominant = null;
    for (const item of validItems) {
        if (!dominant || item.subIndex > dominant.subIndex) dominant = item;
    }

    // CPCB-style AQI needs at least three valid pollutant sub-indices.
    const aqi = validItems.length >= 3 && dominant ? dominant.subIndex : null;
    return {
        aqi,
        dominant,
        items,
        byId: Object.fromEntries(items.map((item) => [item.id, item]))
    };
}

function findCurrentHourIndex(times, currentTime) {
    if (!Array.isArray(times) || times.length === 0) return -1;
    const target = String(currentTime || "").slice(0, 13);
    for (let index = times.length - 1; index >= 0; index -= 1) {
        if (String(times[index]).slice(0, 13) <= target) return index;
    }
    return 0;
}

function buildDailyForecast(hourly, endIndex) {
    const daily = new Map();
    const pm25 = hourly.pm2_5 || [];

    hourly.time.forEach((time, index) => {
        const date = String(time).slice(0, 10);
        const value = pm25[index];
        if (!Number.isFinite(value)) return;
        if (!daily.has(date)) daily.set(date, []);
        daily.get(date).push(value);
    });

    const today = String(hourly.time[endIndex] || hourly.time[0]).slice(0, 10);
    const dates = [...daily.keys()].filter((date) => date >= today).slice(0, 5);

    return dates.map((date, index) => {
        const values = daily.get(date);
        const average = values.reduce((total, value) => total + value, 0) / values.length;
        return {
            date,
            average,
            level: getPm25Level(average),
            isToday: index === 0
        };
    });
}

/* --------------------------------------------------------------------------
   Data loading
   -------------------------------------------------------------------------- */

async function fetchJson(url, failureMessage) {
    const controller = new AbortController();
    const timeout = window.setTimeout(() => controller.abort(), 20000);
    try {
        const response = await fetch(url, { signal: controller.signal });
        if (!response.ok) throw new Error(`${failureMessage} (HTTP ${response.status})`);
        return await response.json();
    } catch (error) {
        if (error && error.name === "AbortError") {
            throw new Error(`${failureMessage} The request timed out.`);
        }
        if (error instanceof TypeError) {
            throw new Error(`${failureMessage} Check your internet connection and try again.`);
        }
        throw error;
    } finally {
        window.clearTimeout(timeout);
    }
}

async function resolveLocation(query) {
    const presetKey = Object.keys(CITIES).find((name) => name.toLowerCase() === query.toLowerCase());
    if (presetKey) {
        return {
            name: presetKey,
            admin1: CITIES[presetKey].state,
            latitude: CITIES[presetKey].latitude,
            longitude: CITIES[presetKey].longitude
        };
    }

    const url = new URL("https://geocoding-api.open-meteo.com/v1/search");
    url.searchParams.set("name", query);
    url.searchParams.set("count", "10");
    url.searchParams.set("language", "en");
    url.searchParams.set("format", "json");

    const data = await fetchJson(url.toString(), "City search is unavailable right now.");
    const results = Array.isArray(data.results) ? data.results : [];
    const indianResult = results.find((place) => place.country_code === "IN");

    if (!indianResult) {
        throw new Error(`We could not find an Indian city called “${query}”. Check the spelling and try another city.`);
    }

    return {
        name: indianResult.name,
        admin1: indianResult.admin1 || "India",
        latitude: indianResult.latitude,
        longitude: indianResult.longitude
    };
}

async function fetchAirQuality(location) {
    const url = new URL("https://air-quality-api.open-meteo.com/v1/air-quality");
    url.searchParams.set("latitude", String(location.latitude));
    url.searchParams.set("longitude", String(location.longitude));
    url.searchParams.set(
        "current",
        "pm2_5,pm10,carbon_monoxide,nitrogen_dioxide,ozone,sulphur_dioxide"
    );
    url.searchParams.set("hourly", POLLUTANTS.map((pollutant) => pollutant.key).join(","));
    url.searchParams.set("past_days", "1");
    url.searchParams.set("forecast_days", "6");
    url.searchParams.set("timezone", "auto");

    const data = await fetchJson(url.toString(), "Live air-quality data is unavailable right now.");
    if (!data.current || !data.hourly || !Array.isArray(data.hourly.time)) {
        throw new Error("The live air-quality response was incomplete. Please try again.");
    }
    return data;
}

async function fetchWeather(location) {
    const url = new URL("https://api.open-meteo.com/v1/forecast");
    url.searchParams.set("latitude", String(location.latitude));
    url.searchParams.set("longitude", String(location.longitude));
    url.searchParams.set("current", "temperature_2m,relative_humidity_2m,wind_speed_10m");
    url.searchParams.set("timezone", "auto");

    const data = await fetchJson(url.toString(), "Live weather data is unavailable right now.");
    return data.current || {};
}

/* --------------------------------------------------------------------------
   Rendering
   -------------------------------------------------------------------------- */

function setStatus(message, mode = "loading") {
    const banner = $("status");
    banner.classList.remove("is-loading", "is-success", "is-error");
    if (mode) banner.classList.add(`is-${mode}`);
    $("statusText").textContent = message;
}

function setLoading(isLoading) {
    const button = $("searchButton");
    button.disabled = isLoading;
    button.classList.toggle("is-loading", isLoading);
    button.textContent = isLoading ? "Loading live data…" : "Show air quality";
}

function showError(message) {
    $("errorText").textContent = `${message} Bharat AI never invents readings.`;
    $("errorBox").hidden = false;
}

function hideError() {
    $("errorBox").hidden = true;
}

function setActiveCity(name) {
    document.querySelectorAll("[data-city]").forEach((button) => {
        const isActive = button.dataset.city.toLowerCase() === String(name).toLowerCase();
        button.classList.toggle("is-active", isActive);
        if (button.classList.contains("city-card")) {
            button.setAttribute("aria-pressed", String(isActive));
        }
    });
}

function applyRing(element, aqi, color) {
    const percent = Number.isFinite(aqi) ? Math.max(0, Math.min(100, (aqi / AQI_MAX) * 100)) : 0;
    element.style.setProperty("--value", percent.toFixed(1));
    element.style.setProperty("--ring-color", color);
}

function applyCategoryPill(element, category) {
    element.textContent = category.name;
    element.style.color = category.color;
    element.style.borderColor = hexToRgba(category.color, 0.34);
    element.style.backgroundColor = hexToRgba(category.color, 0.11);
}

function renderHero(location, data, breakdown) {
    const aqi = breakdown.aqi;
    const category = getAqiCategory(aqi);
    const copy = CATEGORY_COPY[category.name];

    $("heroCity").textContent = location.name;
    $("heroAqi").textContent = Number.isFinite(aqi) ? formatNumber(aqi) : "--";
    $("heroCategory").textContent = Number.isFinite(aqi) ? category.name : "AQI unavailable";
    $("heroCategory").style.color = category.color;
    $("heroAdvice").textContent = copy
        ? copy.hero
        : "Live pollutant readings loaded, but there are not enough valid sub-indices to calculate AQI.";
    $("heroPm25").textContent = formatConcentration(data.current.pm2_5);
    $("heroPm10").textContent = formatConcentration(data.current.pm10);

    const [updatedDate, updatedClock] = formatApiTime(data.current.time, true).split(", ");
    $("heroUpdated").textContent = updatedClock || updatedDate || "--";
    $("heroUpdatedDate").textContent = `${updatedDate || ""} · local time`.trim();

    $("heroRing").setAttribute(
        "aria-label",
        Number.isFinite(aqi) ? `Calculated AQI in ${location.name}: ${aqi}, ${category.name}` : "Calculated AQI unavailable"
    );
    applyRing($("heroRing"), aqi, category.color);
}

function renderDashboard(location, data, breakdown) {
    const aqi = breakdown.aqi;
    const category = getAqiCategory(aqi);
    const copy = CATEGORY_COPY[category.name];
    const current = data.current;

    $("cityName").textContent = `${location.name}, ${location.admin1 || "India"}`;
    $("updateTime").textContent = `Model time: ${formatApiTime(current.time)} (${data.timezone || "local time"})`;

    $("aqiValue").textContent = Number.isFinite(aqi) ? formatNumber(aqi) : "--";
    applyCategoryPill($("aqiCategory"), category);
    applyRing($("aqiGauge"), aqi, category.color);
    $("aqiGauge").setAttribute(
        "aria-label",
        Number.isFinite(aqi) ? `Calculated AQI: ${aqi}, ${category.name}` : "Calculated AQI unavailable"
    );

    if (Number.isFinite(aqi)) {
        $("aqiHeadline").textContent = copy.title;
        $("aqiMeta").textContent = breakdown.dominant
            ? `${breakdown.dominant.label} is the dominant pollutant, based on its trailing ${breakdown.dominant.window}-hour average.`
            : "Calculated from trailing pollutant averages.";
    } else {
        $("aqiHeadline").textContent = "Not enough pollutants for an AQI";
        $("aqiMeta").textContent = "At least three valid pollutant sub-indices are needed for a CPCB-style AQI calculation.";
    }

    const markerPercent = Number.isFinite(aqi) ? Math.max(0, Math.min(100, (aqi / AQI_MAX) * 100)) : 0;
    $("scaleMarker").style.setProperty("--pos", `${markerPercent.toFixed(1)}%`);

    $("guidanceTitle").textContent = copy ? copy.title : "Check back shortly";
    $("guidanceText").textContent = copy
        ? copy.text
        : "Live data arrived, but the AQI could not be calculated. Pollutant concentrations are still shown below.";

    const weather = data.weather || {};
    $("tempValue").textContent = Number.isFinite(weather.temperature_2m) ? `${formatNumber(weather.temperature_2m, 1)}°C` : "--";
    $("humidityValue").textContent = Number.isFinite(weather.relative_humidity_2m) ? `${formatNumber(weather.relative_humidity_2m)}%` : "--";
    $("windValue").textContent = Number.isFinite(weather.wind_speed_10m) ? `${formatNumber(weather.wind_speed_10m, 1)} km/h` : "--";

    // Pollutant cards
    const currentConcentration = {
        pm25: current.pm2_5,
        pm10: current.pm10,
        no2: current.nitrogen_dioxide,
        so2: current.sulphur_dioxide,
        co: current.carbon_monoxide,
        o3: current.ozone
    };

    for (const [id, concentration] of Object.entries(currentConcentration)) {
        const item = breakdown.byId[id];
        $(`${id}Value`).textContent = formatConcentration(concentration);

        const subElement = $(`${id}Sub`);
        if (Number.isFinite(item.subIndex)) {
            const subCategory = getAqiCategory(item.subIndex);
            subElement.textContent = `SI ${formatNumber(item.subIndex)}`;
            subElement.style.color = subCategory.color;
            subElement.title = `${item.label} sub-index (${item.window}-hour average)`;
            $(`${id}Bar`).style.width = `${Math.max(3, Math.min(100, (item.subIndex / AQI_MAX) * 100))}%`;
            $(`${id}Bar`).style.background = `linear-gradient(90deg, ${hexToRgba(subCategory.color, 0.65)}, ${subCategory.color})`;
        } else {
            subElement.textContent = "SI --";
            subElement.style.color = "";
            subElement.title = "Sub-index unavailable";
            $(`${id}Bar`).style.width = "0%";
        }
    }
}

function renderForecast(daily, timezone) {
    const grid = $("forecastGrid");
    grid.replaceChildren();

    if (!daily.length) {
        const placeholder = document.createElement("div");
        placeholder.className = "forecast-placeholder";
        placeholder.textContent = "No forecast values are available for this location.";
        grid.appendChild(placeholder);
        updateChart([], []);
        return;
    }

    for (const [index, day] of daily.entries()) {
        const card = document.createElement("article");
        card.className = `forecast-card${day.isToday ? " featured" : ""}`;

        const dayLabel = document.createElement("span");
        dayLabel.className = "forecast-day";
        dayLabel.textContent = day.isToday ? "Today" : (index === 1 ? "Tomorrow" : weekdayShort(day.date));

        const dateLabel = document.createElement("span");
        dateLabel.className = "forecast-date";
        dateLabel.textContent = formatForecastDate(day.date);

        const value = document.createElement("strong");
        value.textContent = formatNumber(day.average, 1);

        const unit = document.createElement("span");
        unit.className = "forecast-unit";
        unit.textContent = "µg/m³ · daily avg PM2.5";

        const level = document.createElement("span");
        level.className = "forecast-level";
        level.textContent = `${day.level} concentration`;

        card.append(dayLabel, dateLabel, value, unit, level);
        grid.appendChild(card);
    }

    updateChart(
        daily.map((day) => formatForecastDate(day.date)),
        daily.map((day) => Number(day.average.toFixed(2)))
    );
}

function updateChart(labels, values) {
    const canvas = $("forecastChart");
    if (!canvas) return;

    const wrap = canvas.parentElement;

    if (state.forecastChart) {
        state.forecastChart.destroy();
        state.forecastChart = null;
    }

    if (typeof Chart === "undefined") {
        wrap.innerHTML = '<div class="forecast-placeholder">The chart library could not load. Forecast values are listed above.</div>';
        return;
    }

    if (!labels.length) {
        wrap.innerHTML = '<div class="forecast-placeholder">No chart data is available.</div>';
        return;
    }

    // Recreate the canvas if a previous fallback message replaced it.
    if (!document.body.contains(canvas)) {
        const freshCanvas = document.createElement("canvas");
        freshCanvas.id = "forecastChart";
        freshCanvas.setAttribute("role", "img");
        freshCanvas.setAttribute("aria-label", "Five-day PM2.5 forecast chart");
        wrap.replaceChildren(freshCanvas);
    }

    const activeCanvas = $("forecastChart");
    const context = activeCanvas.getContext("2d");
    const gradient = context.createLinearGradient(0, 0, 0, 300);
    gradient.addColorStop(0, "rgba(52, 216, 164, 0.34)");
    gradient.addColorStop(1, "rgba(52, 216, 164, 0.015)");

    state.forecastChart = new Chart(activeCanvas, {
        type: "line",
        data: {
            labels,
            datasets: [{
                label: "PM2.5 (µg/m³)",
                data: values,
                borderColor: "#34d8a4",
                backgroundColor: gradient,
                borderWidth: 3,
                fill: true,
                tension: 0.38,
                pointRadius: 5,
                pointHoverRadius: 7,
                pointBackgroundColor: "#6df2c7",
                pointBorderColor: "#06231b",
                pointBorderWidth: 2
            }]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            interaction: { mode: "index", intersect: false },
            plugins: {
                legend: { display: false },
                tooltip: {
                    backgroundColor: "rgba(6, 22, 19, 0.96)",
                    borderColor: "rgba(140, 214, 189, 0.28)",
                    borderWidth: 1,
                    padding: 12,
                    titleFont: { family: "DM Sans", size: 12, weight: "700" },
                    bodyFont: { family: "DM Sans", size: 12 },
                    displayColors: false,
                    callbacks: {
                        label: (context) => ` ${Number(context.parsed.y).toFixed(1)} µg/m³ average PM2.5`
                    }
                }
            },
            scales: {
                x: {
                    grid: { display: false },
                    border: { display: false },
                    ticks: { color: "#9bb6ad", font: { family: "DM Sans", size: 12 } }
                },
                y: {
                    beginAtZero: true,
                    grid: { color: "rgba(140, 214, 189, 0.09)" },
                    border: { display: false },
                    ticks: {
                        color: "#9bb6ad",
                        padding: 8,
                        font: { family: "DM Sans", size: 12 }
                    },
                    title: {
                        display: true,
                        text: "PM2.5 (µg/m³)",
                        color: "#9fb9b0",
                        font: { family: "DM Sans", size: 11 }
                    }
                }
            }
        }
    });
}

function renderAll(location, data) {
    const endIndex = findCurrentHourIndex(data.hourly.time, data.current.time);
    if (endIndex < 0) {
        throw new Error("No hourly air-quality values were returned for this city.");
    }

    const breakdown = computeAqiBreakdown(data.hourly, endIndex);
    const daily = buildDailyForecast(data.hourly, endIndex);

    renderHero(location, data, breakdown);
    renderDashboard(location, data, breakdown);
    renderForecast(daily, data.timezone);
    setActiveCity(location.name);
    state.hasRendered = true;
}

/* --------------------------------------------------------------------------
   Main search / load routine
   -------------------------------------------------------------------------- */

async function loadCity(rawCity) {
    const query = String(rawCity || "").trim();
    if (!query) {
        setStatus("Please enter an Indian city name to search.", "error");
        $("cityInput").focus();
        return;
    }

    const requestId = ++state.requestId;
    state.lastQuery = query;
    hideError();
    setLoading(true);
    setStatus(`Searching for ${query} and loading live air quality…`, "loading");

    try {
        const location = await resolveLocation(query);
        if (requestId !== state.requestId) return;

        setStatus(`Loading live air quality for ${location.name}…`, "loading");
        const [data, weather] = await Promise.all([
            fetchAirQuality(location),
            fetchWeather(location).catch(() => null)
        ]);
        if (requestId !== state.requestId) return;

        data.weather = weather || {};
        renderAll(location, data);
        state.currentLocation = location;
        state.lastQuery = location.name;
        $("cityInput").value = location.name;
        document.title = `${location.name} AQI · Bharat AI`;
        setStatus(
            `Live data loaded for ${location.name}. AQI is calculated from trailing pollutant averages and is not an official CPCB bulletin.`,
            "success"
        );
    } catch (error) {
        if (requestId !== state.requestId) return;
        const message = error instanceof Error ? error.message : "Something went wrong while loading live data.";
        setStatus(message, "error");
        showError(message);
    } finally {
        if (requestId === state.requestId) setLoading(false);
    }
}

/* --------------------------------------------------------------------------
   Events & startup
   -------------------------------------------------------------------------- */

function closeMobileNav() {
    const nav = $("primaryNav");
    const toggle = $("navToggle");
    nav.classList.remove("is-open");
    toggle.setAttribute("aria-expanded", "false");
    toggle.setAttribute("aria-label", "Open navigation menu");
}

function setupEvents() {
    $("cityForm").addEventListener("submit", (event) => {
        event.preventDefault();
        loadCity($("cityInput").value);
    });

    document.querySelectorAll("[data-city]").forEach((button) => {
        button.addEventListener("click", () => {
            const city = button.dataset.city;
            $("cityInput").value = city;
            loadCity(city);

            const dashboard = $("dashboard");
            const top = dashboard.getBoundingClientRect().top + window.scrollY - 80;
            window.scrollTo({ top, behavior: "smooth" });
            closeMobileNav();
        });
    });

    $("retryButton").addEventListener("click", () => {
        loadCity(state.lastQuery);
    });

    $("navToggle").addEventListener("click", () => {
        const nav = $("primaryNav");
        const toggle = $("navToggle");
        const isOpen = nav.classList.toggle("is-open");
        toggle.setAttribute("aria-expanded", String(isOpen));
        toggle.setAttribute("aria-label", isOpen ? "Close navigation menu" : "Open navigation menu");
    });

    document.querySelectorAll("#primaryNav a").forEach((link) => {
        link.addEventListener("click", closeMobileNav);
    });

    document.addEventListener("click", (event) => {
        const nav = $("primaryNav");
        const toggle = $("navToggle");
        if (!nav.classList.contains("is-open")) return;
        if (nav.contains(event.target) || toggle.contains(event.target)) return;
        closeMobileNav();
    });

    document.addEventListener("keydown", (event) => {
        if (event.key === "Escape") closeMobileNav();
    });

    window.addEventListener("scroll", () => {
        document.querySelector(".site-header").classList.toggle("is-scrolled", window.scrollY > 12);
    }, { passive: true });

    // Redraw the chart when the page transitions between breakpoints.
    let resizeTimer = null;
    window.addEventListener("resize", () => {
        window.clearTimeout(resizeTimer);
        resizeTimer = window.setTimeout(() => {
            if (state.forecastChart) state.forecastChart.resize();
        }, 150);
    });
}

function init() {
    $("year").textContent = String(new Date().getFullYear());
    $("cityInput").value = DEFAULT_CITY;
    setActiveCity(DEFAULT_CITY);
    setupEvents();
    loadCity(DEFAULT_CITY);
}

if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", init);
} else {
    init();
}
