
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
            data.advice || "Follow your local waste segregation guidelines.";

        resultBox.hidden = false;
        statusMessage.textContent = "Image classified successfully!";

    } catch (error) {
        statusMessage.textContent = error.message;
    } finally {
        scanButton.disabled = false;
    }
});
