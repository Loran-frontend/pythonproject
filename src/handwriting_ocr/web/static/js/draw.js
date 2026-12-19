(() => {
    const canvas = document.getElementById("drawingCanvas");
    if (!canvas) return;

    const context = canvas.getContext("2d", { willReadFrequently: true });
    const recognizeButton = document.getElementById("recognizeButton");
    const clearButton = document.getElementById("clearButton");
    const alertBox = document.getElementById("alertBox");
    const emptyResult = document.getElementById("emptyResult");
    const resultContent = document.getElementById("resultContent");
    const resultStatus = document.getElementById("resultStatus");
    const buttonSpinner = document.getElementById("buttonSpinner");
    const buttonText = document.getElementById("buttonText");
    let drawing = false;
    let hasInk = false;
    let predictionId = null;

    function resetCanvas() {
        context.fillStyle = "#ffffff";
        context.fillRect(0, 0, canvas.width, canvas.height);
        context.strokeStyle = "#111827";
        context.lineWidth = 24;
        context.lineCap = "round";
        context.lineJoin = "round";
        hasInk = false;
        predictionId = null;
        emptyResult.classList.remove("d-none");
        resultContent.classList.add("d-none");
        resultStatus.textContent = "Ожидает рисунок";
        hideAlert();
    }

    function pointFromEvent(event) {
        const rectangle = canvas.getBoundingClientRect();
        return {
            x: (event.clientX - rectangle.left) * (canvas.width / rectangle.width),
            y: (event.clientY - rectangle.top) * (canvas.height / rectangle.height),
        };
    }

    canvas.addEventListener("pointerdown", (event) => {
        drawing = true;
        hasInk = true;
        canvas.setPointerCapture(event.pointerId);
        const point = pointFromEvent(event);
        context.beginPath();
        context.moveTo(point.x, point.y);
        context.lineTo(point.x + 0.01, point.y + 0.01);
        context.stroke();
    });

    canvas.addEventListener("pointermove", (event) => {
        if (!drawing) return;
        const point = pointFromEvent(event);
        context.lineTo(point.x, point.y);
        context.stroke();
    });

    ["pointerup", "pointercancel", "pointerleave"].forEach((eventName) => {
        canvas.addEventListener(eventName, () => {
            drawing = false;
            context.closePath();
        });
    });

    function showAlert(message, type = "danger") {
        alertBox.className = `alert alert-${type}`;
        alertBox.textContent = message;
    }

    function hideAlert() {
        alertBox.className = "alert d-none";
        alertBox.textContent = "";
    }

    function setLoading(isLoading) {
        recognizeButton.disabled = isLoading;
        clearButton.disabled = isLoading;
        buttonSpinner.classList.toggle("d-none", !isLoading);
        buttonText.textContent = isLoading ? "Распознаём…" : "Распознать";
    }

    function externalLabel(status) {
        return {
            success: ["Получен", "text-bg-success"],
            no_text: ["Символ не найден", "text-bg-warning"],
            timeout: ["Тайм-аут", "text-bg-warning"],
            not_configured: ["Нет ключа", "text-bg-secondary"],
            unavailable: ["Недоступен", "text-bg-danger"],
            error: ["Ошибка", "text-bg-danger"],
        }[status] || [status, "text-bg-secondary"];
    }

    function renderResult(data) {
        predictionId = data.prediction_id;
        emptyResult.classList.add("d-none");
        resultContent.classList.remove("d-none");
        resultStatus.textContent = `Запись #${predictionId}`;
        document.getElementById("localCharacter").textContent = data.local.character;
        document.getElementById("localConfidence").textContent = `${(data.local.confidence * 100).toFixed(1)}% уверенности`;

        document.getElementById("externalCharacter").textContent = data.external.character || "—";
        const externalStatus = document.getElementById("externalStatus");
        const [label, badgeClass] = externalLabel(data.external.status);
        externalStatus.textContent = label;
        externalStatus.className = `badge ${badgeClass}`;
        document.getElementById("externalDetail").textContent =
            data.external.status === "success"
                ? "Ответ внешнего сервиса"
                : (data.external.error || "Внешний сервис не вернул символ");

        const list = document.getElementById("topPredictions");
        list.replaceChildren();
        data.local.top3.forEach((prediction) => {
            const percent = prediction.confidence * 100;
            const row = document.createElement("div");
            row.className = "prediction-row";
            row.innerHTML = `
                <span class="prediction-symbol"></span>
                <div class="progress" role="progressbar" aria-valuenow="${percent.toFixed(1)}" aria-valuemin="0" aria-valuemax="100">
                    <div class="progress-bar" style="width: ${percent}%"></div>
                </div>
                <span class="prediction-percent">${percent.toFixed(1)}%</span>`;
            row.querySelector(".prediction-symbol").textContent = prediction.character;
            list.appendChild(row);
        });

        document.getElementById("feedbackQuestion").classList.remove("d-none");
        document.getElementById("correctionForm").classList.add("d-none");
        document.getElementById("feedbackSaved").classList.add("d-none");
    }

    async function recognize() {
        if (!hasInk) {
            showAlert("Сначала нарисуйте один символ.", "warning");
            return;
        }

        hideAlert();
        setLoading(true);
        try {
            const response = await fetch("/api/predict", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ image_data: canvas.toDataURL("image/png") }),
            });
            const data = await response.json();
            if (!response.ok) throw new Error(data.error || "Не удалось распознать изображение");
            renderResult(data);
        } catch (error) {
            showAlert(error.message || "Сервер недоступен");
        } finally {
            setLoading(false);
        }
    }

    async function sendFeedback(isCorrect, correctedCharacter = null) {
        if (!predictionId) return;
        try {
            const response = await fetch(`/api/predictions/${predictionId}/feedback`, {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({
                    is_correct: isCorrect,
                    corrected_character: correctedCharacter,
                }),
            });
            const data = await response.json();
            if (!response.ok) throw new Error(data.error || "Не удалось сохранить отзыв");
            document.getElementById("feedbackQuestion").classList.add("d-none");
            document.getElementById("correctionForm").classList.add("d-none");
            document.getElementById("feedbackSaved").classList.remove("d-none");
        } catch (error) {
            showAlert(error.message);
        }
    }

    recognizeButton.addEventListener("click", recognize);
    clearButton.addEventListener("click", resetCanvas);
    document.getElementById("correctButton").addEventListener("click", () => sendFeedback(true));
    document.getElementById("incorrectButton").addEventListener("click", () => {
        document.getElementById("feedbackQuestion").classList.add("d-none");
        document.getElementById("correctionForm").classList.remove("d-none");
    });
    document.getElementById("saveCorrectionButton").addEventListener("click", () => {
        sendFeedback(false, document.getElementById("correctCharacter").value);
    });

    resetCanvas();
})();
