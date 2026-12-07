
// Shorter way to access an HTML element
function $(id) {
    return document.getElementById(id);
}


// Display a list of tokens
function showChips(id, words) {

    const container = $(id);
    container.textContent = "";

    if (words.length === 0) {
        container.textContent = "No tokens";
        return;
    }

    for (const word of words) {
        const chip = document.createElement("span");

        chip.className = "chip";
        chip.textContent = word;

        container.appendChild(chip);
    }
}


// Load information about the trained Python model
async function loadStatus() {

    try {
        const response = await fetch(API_BASE_URL + "/status");

        if (!response.ok) {
            throw new Error("Backend unavailable");
        }

        const data = await response.json();

        $("model-status").textContent = "● Model ready";

        $("review-count").textContent = data.reviews_scraped;
        $("vocab-size").textContent = data.vocab_size;
        $("max-len").textContent = data.max_len;

        // Display the generated Python word cloud
        if (data.wordcloud_b64) {
            $("wordcloud-img").src =
                "data:image/png;base64," + data.wordcloud_b64;

            $("wordcloud-img").hidden = false;
        }

        // Display LSA topics
        const container = $("lsa-topics");
        container.textContent = "";

        data.lsa_topics.forEach((words, index) => {

            const topic = document.createElement("div");
            topic.className = "topic";

            const heading = document.createElement("h3");
            heading.textContent = "Topic " + (index + 1);

            const terms = document.createElement("p");
            terms.textContent = words.join(" · ");

            topic.append(heading, terms);
            container.appendChild(topic);
        });

    } catch (error) {
        $("model-status").textContent = "Backend unavailable";
        $("lsa-topics").textContent = "Could not load corpus.";
    }
}


// Display a probability bar
function showProbability(label, value) {

    $(label + "-value").textContent = value + "%";
    $(label + "-bar").style.width = value + "%";
}


// Display TF-IDF features as horizontal bars
function showFeatures(features) {

    const container = $("step-tfidf");
    container.textContent = "";

    if (features.length === 0) {
        container.textContent = "No matching vocabulary features";
        return;
    }

    for (const feature of features) {

        const row = document.createElement("div");
        row.className = "feature";

        const label = document.createElement("div");
        label.className = "bar-label";

        const term = document.createElement("span");
        term.textContent = feature.term;

        const score = document.createElement("span");
        score.textContent = feature.score;

        label.append(term, score);

        const track = document.createElement("div");
        track.className = "track";

        const bar = document.createElement("div");
        bar.className = "bar";

        bar.style.width = (feature.score * 100) + "%";

        track.appendChild(bar);
        row.append(label, track);

        container.appendChild(row);
    }
}


// Send a review to the Python backend
async function analyzeReview() {

    const text = $("review-input").value.trim();

    if (!text) {
        $("analysis-status").textContent = "Please enter a review.";
        return;
    }

    const button = $("analyze-btn");

    button.disabled = true;
    button.textContent = "Processing...";
    $("analysis-status").textContent = "Running Python pipeline...";

    try {

        const response = await fetch(API_BASE_URL + "/analyze", {
            method: "POST",
            headers: {
                "Content-Type": "application/json"
            },
            body: JSON.stringify({ text: text })
        });

        if (!response.ok) {
            throw new Error("Python analysis failed");
        }

        const data = await response.json();
        const steps = data.steps;

        // Text preprocessing
        $("step-regex").textContent = steps.regex_cleaned;

        showChips("step-tokens", steps.tokens);

        showChips("step-filtered", steps.filtered_tokens);

        const lemmas = [];

        for (let i = 0; i < steps.pos_tags.length; i++) {

            const word = steps.pos_tags[i][0];
            const tag = steps.pos_tags[i][1];
            const lemma = steps.lemmatized[i];

            lemmas.push(word + " (" + tag + ") → " + lemma);
        }

        showChips("step-lemmas", lemmas);

        $("step-cleaned").textContent = steps.cleaned_text;

        // Text representation
        showChips("step-encoded", data.keras_encoded);

        showChips("step-padded", data.keras_padded_preview);

        showFeatures(data.tfidf_features);

        // Classification result
        $("verdict-label").textContent = data.prediction;

        $("verdict-label").className =
            data.prediction.toLowerCase();

        $("verdict-confidence").textContent =
            data.confidence + "%";

        showProbability("positive", data.probabilities.positive);

        showProbability("negative", data.probabilities.negative);

        // Warn when the review has no known features
        if (data.tfidf_features.length === 0) {

            $("feature-warning").textContent =
                "No known features. This prediction has no word-level evidence.";

        } else {
            $("feature-warning").textContent = "";
        }

        $("analysis-status").textContent = "Analysis complete.";

    } catch (error) {

        $("analysis-status").textContent =
            error.message + ". Check the Python backend.";

    } finally {

        button.disabled = false;
        button.textContent = "▶ Run analysis";
    }
}


// Sample reviews for experimentation
$("positive-example").onclick = function () {

    $("review-input").value =
        "The battery life is excellent, the display is beautiful, " +
        "and performance is smooth for everyday tasks.";
};

$("negative-example").onclick = function () {

    $("review-input").value =
        "The laptop is slow, storage is limited, " +
        "and the battery drains too quickly.";
};

$("mixed-example").onclick = function () {

    $("review-input").value =
        "The display is excellent and the laptop is lightweight, " +
        "but the memory and storage are disappointing.";
};


// Connect the button and initialize the page
$("analyze-btn").addEventListener("click", analyzeReview);

loadStatus();
