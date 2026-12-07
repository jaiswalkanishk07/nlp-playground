const isLocal =
    location.hostname === "localhost" ||
    location.hostname === "127.0.0.1";

const API_BASE_URL = isLocal
    ? "http://127.0.0.1:8000"
    : "https://YOUR-SERVICE.onrender.com";
