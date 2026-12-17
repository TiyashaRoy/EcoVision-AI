
const imageInput = document.getElementById("imageInput");
const imagePreview = document.getElementById("imagePreview");
const previewContainer = document.getElementById("previewContainer");
const scanButton = document.getElementById("scanButton");

const statusMessage = document.getElementById("statusMessage");
const resultBox = document.getElementById("resultBox");

imageInput.addEventListener("change", function () {
    const file = imageInput.files[0];

    resultBox.hidden = true;
    statusMessage.textContent = "";

    if (!file) {
        previewContainer.style.display = "none";
        return;
    }

    if (!file.type.startsWith("image/")) {
        statusMessage.textContent = "Please select a valid image.";
        imageInput.value = "";
        previewContainer.style.display = "none";
        return;
    }

    imagePreview.src = URL.createObjectURL(file);
    previewContainer.style.display = "block";
});

scanButton.addEventListener("click", async function () {
    const file = imageInput.files[0];

    if (!file) {
        statusMessage.textContent = "Please upload an image first.";
        return;
    }

    const formData = new FormData();
    formData.append("image", file);

    scanButton.disabled = true;
    statusMessage.textContent = "Analyzing your image...";
    resultBox.hidden = true;

    try {
        const response = await fetch("/predict", {
            method: "POST",
            body: formData
        });

        const data = await response.json();

        if (!response.ok) {
            throw new Error(data.error || "Something went wrong.");
        }

        document.getElementById("category").textContent = data.category;
        document.getElementById("confidence").textContent =
            data.confidence + "%";

        document.getElementById("advice").textContent =
          

const advice = data.advice || {};

const preparationSteps = Array.isArray(advice.preparation)
    ? advice.preparation
    : [];

document.getElementById("advice").innerHTML = `
    <h3>♻️ Recycling Recommendation</h3>
    <p>${advice.recommendation || "No recommendation available."}</p>

    <h3>Preparation Steps</h3>
    <ul>
        ${preparationSteps.map(step => `<li>${step}</li>`).join("")}
    </ul>

    <h3>Disposal Instructions</h3>
    <p>${advice.disposal || "Follow your local disposal guidelines."}</p>
`;



        resultBox.hidden = false;
        statusMessage.textContent = "Image classified successfully!";

    } catch (error) {
        statusMessage.textContent = error.message;
    } finally {
        scanButton.disabled = false;
    }
});
