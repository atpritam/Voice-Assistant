const socket = io({ autoConnect: false })

const DOM = {
  orb: null,
  orbContainer: null,
  voiceStatus: null,
  userTranscript: null,
  assistantTranscript: null,
  responseAudio: null,
  modeToggle: null,
  voiceContainer: null,
  chatContainer: null,
  chatMessages: null,
  chatInput: null,
  sendBtn: null,
  chatResponseAudio: null,
}

let mediaRecorder = null
let audioChunks = []
let isRecording = false
let isProcessing = false
let isConnected = false
let currentMode = "voice"
let conversationHistory = []
let pendingInput = null
let checkoutChallenge = null
let checkoutPending = false
let checkoutRetry = false
let cartRevision = null

const dollars = new Intl.NumberFormat("en-US", { style: "currency", currency: "USD" })

function initializeDOM() {
  DOM.orb = document.getElementById("orb")
  DOM.orbContainer = document.getElementById("orbContainer")
  DOM.voiceStatus = document.querySelector(".status-message")
  DOM.userTranscript = document.getElementById("userTranscript")
  DOM.assistantTranscript = document.getElementById("assistantTranscript")
  DOM.responseAudio = document.getElementById("responseAudio")
  DOM.modeToggle = document.getElementById("modeToggle")
  DOM.voiceContainer = document.getElementById("voiceContainer")
  DOM.chatContainer = document.getElementById("chatContainer")
  DOM.chatMessages = document.getElementById("chatMessages")
  DOM.chatInput = document.getElementById("chatInput")
  DOM.sendBtn = document.getElementById("sendBtn")
  DOM.chatResponseAudio = document.getElementById("chatResponseAudio")
  for (const id of ["cartPanel", "cartSubtotal", "cartItems", "checkoutStatus", "checkoutControls",
    "confirmCheckout", "cancelCheckout", "orderReceipt"]) {
    DOM[id] = document.getElementById(id)
  }
}

function initializeEventListeners() {
  DOM.orbContainer.addEventListener("click", handleOrbClick)
  DOM.responseAudio.addEventListener("ended", handleAudioEnded)
  DOM.chatResponseAudio.addEventListener("ended", () => console.log("Chat audio playback ended"))
  DOM.modeToggle.addEventListener("click", toggleMode)
  DOM.sendBtn.addEventListener("click", sendTextMessage)
  DOM.chatInput.addEventListener("keypress", (e) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault()
      sendTextMessage()
    }
  })

  socket.on("connect", handleConnect)
  socket.on("disconnect", handleDisconnect)
  socket.on("transcription_status", handleTranscriptionStatus)
  socket.on("transcription_result", handleTranscriptionResult)
  socket.on("voice_response", handleVoiceResponse)
  socket.on("text_response", handleTextResponse)
  socket.on("error", handleError)
  socket.on("history_cleared", () => {
    conversationHistory = []
    DOM.chatMessages.replaceChildren()
    clearCheckout()
  })
  socket.on("action_state", ({ cart }) => {
    DOM.cartPanel.hidden = false
    renderCart(cart)
  })
  socket.on("checkout_challenge", (challenge) => {
    if (challenge.cart_revision !== cartRevision) return
    checkoutChallenge = challenge
    checkoutRetry = false
    DOM.checkoutStatus.textContent = "Review ready. Confirm to create a local demonstration order."
    DOM.cartPanel.open = true
    updateCheckoutControls()
  })
  DOM.confirmCheckout.addEventListener("click", () => sendCheckout("confirm_checkout"))
  DOM.cancelCheckout.addEventListener("click", () => sendCheckout("cancel_checkout"))
}

function handleConnect() {
  console.log("Connected to server")
  isConnected = true
  updateConnectionStatus(true)
  updateStatusMessage("Tap to speak")
  conversationHistory = []
  DOM.chatMessages.replaceChildren()
}

function handleDisconnect() {
  console.log("Disconnected from server")
  isConnected = false
  pendingInput = null
  checkoutPending = false
  cartRevision = null
  clearCheckout()
  DOM.cartPanel.hidden = true
  DOM.cartPanel.open = false
  DOM.orderReceipt.hidden = true
  DOM.orderReceipt.textContent = ""
  if (isRecording && mediaRecorder?.state === "recording") stopRecording()
  isProcessing = false
  setOrbState("")
  DOM.sendBtn.disabled = false
  removeLoadingIndicator()
  updateConnectionStatus(false)
  updateStatusMessage("Disconnected")
}

function updateConnectionStatus(connected) {
  DOM.orb.classList.toggle("connected", connected)
}

function updateStatusMessage(message) {
  DOM.voiceStatus.textContent = message
}

function setOrbState(state) {
  DOM.orb.classList.remove("listening", "processing", "speaking")
  if (state) DOM.orb.classList.add(state)
}

function handleOrbClick() {
  if (!isConnected) {
    updateStatusMessage("Not connected")
    return
  }
  isRecording ? stopRecording() : startRecording()
}

async function startRecording() {
  if (checkoutRetry) {
    updateStatusMessage("Retry checkout confirmation first.")
    return
  }
  if (isProcessing || pendingInput || checkoutPending) {
    console.log("Still processing previous request")
    return
  }

  const connectionId = socket.id
  try {
    const stream = await navigator.mediaDevices.getUserMedia({
      audio: {
        channelCount: 1,
        sampleRate: 16000,
        echoCancellation: true,
        noiseSuppression: true,
      },
    })
    if (socket.id !== connectionId || pendingInput || checkoutPending || checkoutRetry || isRecording) {
      stream.getTracks().forEach((track) => track.stop())
      return
    }

    audioChunks = []
    mediaRecorder = new MediaRecorder(stream, { mimeType: "audio/webm;codecs=opus" })

    mediaRecorder.ondataavailable = (event) => {
      if (event.data.size > 0) audioChunks.push(event.data)
    }

    mediaRecorder.onstop = () => handleRecordingStop(connectionId)

    mediaRecorder.start()
    isRecording = true
    updateCheckoutControls()
    setOrbState("listening")
    updateStatusMessage("Listening")
    console.log("Recording started")
  } catch (error) {
    console.error("Error accessing microphone:", error)
    updateStatusMessage("Microphone access denied")
  }
}

function stopRecording() {
  if (mediaRecorder && isRecording) {
    if (isConnected) pendingInput = "voice_input"
    mediaRecorder.stop()
    isRecording = false
    updateCheckoutControls()
    mediaRecorder.stream.getTracks().forEach((track) => track.stop())
    setOrbState("processing")
    updateStatusMessage("Processing")
    console.log("Recording stopped")
  }
}

function handleRecordingStop(connectionId) {
  if (!isConnected || connectionId !== socket.id) return
  isProcessing = true
  pendingInput = "voice_input"
  updateCheckoutControls()
  const audioBlob = new Blob(audioChunks, { type: "audio/webm" })
  const reader = new FileReader()
  reader.onload = () => {
    if (isConnected && connectionId === socket.id) socket.emit("voice_input", { audio: reader.result })
  }
  reader.onerror = () => {
    if (isConnected && connectionId === socket.id) {
      handleError({ source: "voice_input", message: "The recording could not be read." })
    }
  }
  reader.readAsDataURL(audioBlob)
}

function handleTranscriptionStatus(data) {
  console.log("Transcription status:", data.status)
  if (data.status === "processing") {
    setOrbState("processing")
    updateStatusMessage("Transcribing")
  }
}

function handleTranscriptionResult(data) {
  console.log("Transcription result:", data)

  if (data.error) {
    updateStatusMessage(data.error)
    setOrbState("")
    isProcessing = false
    pendingInput = null
    updateCheckoutControls()
    return
  }

  if (data.text) {
    showTranscript(data.text, "user")
    updateStatusMessage("Thinking")
  }
}

function handleVoiceResponse(data) {
  pendingInput = null
  applyTurnCart(data)

  if (data.conversation_history) conversationHistory = data.conversation_history
  if (data.assistant_response) showTranscript(data.assistant_response, "assistant")

  if (data.audio_url) {
    playAudio(data.audio_url, DOM.responseAudio, "speaking", "Speaking")
  } else {
    setOrbState("")
    updateStatusMessage("Tap to speak")
    isProcessing = false
  }
}

function handleTextResponse(data) {
  pendingInput = null
  applyTurnCart(data)

  if (data.conversation_history) conversationHistory = data.conversation_history

  removeLoadingIndicator()

  if (data.assistant_response) {
    const metadata = {
      intent: data.intent_info.intent,
      layer_used: data.intent_info.layer_used,
      similarity: data.intent_info.similarity
    }
    addChatMessage(data.assistant_response, "assistant", metadata)
  }

  if (data.audio_url) playAudio(data.audio_url, DOM.chatResponseAudio)

  DOM.sendBtn.disabled = false
}

function handleError(data) {
  if (pendingInput === data.source) pendingInput = null
  updateCheckoutControls()
  if (data.source === "voice_input" || (!data.source && currentMode === "voice")) {
    updateStatusMessage("Error: " + data.message)
    setOrbState("")
    isProcessing = false
  } else if (data.source === "text_input" || !data.source) {
    removeLoadingIndicator()
    addChatMessage("Error: " + data.message, "system", null)
    DOM.sendBtn.disabled = false
  } else if (data.source === "clear_history" && !DOM.cartPanel.hidden) {
    DOM.checkoutStatus.textContent = data.message
  }
}

function showTranscript(text, type) {
  const transcriptElement = type === "user" ? DOM.userTranscript : DOM.assistantTranscript
  transcriptElement.textContent = text
  transcriptElement.classList.add("show")

  clearTimeout(transcriptElement.hideTimeout)

  if (type === "user") {
    transcriptElement.hideTimeout = setTimeout(() => {
      if (!isProcessing && (!DOM.responseAudio.duration || DOM.responseAudio.ended)) {
        transcriptElement.classList.remove("show")
      }
    }, 8000)
  }
}

function playAudio(audioUrl, audioElement, orbState = null, statusMessage = null) {
  try {
    if (orbState) setOrbState(orbState)
    if (statusMessage) updateStatusMessage(statusMessage)

    audioElement.src = audioUrl
    audioElement.load()
    audioElement.play().catch((error) => {
      console.error("Error playing audio:", error)
      if (audioElement === DOM.responseAudio) handleAudioEnded()
    })
  } catch (error) {
    console.error("Error setting up audio:", error)
    if (audioElement === DOM.responseAudio) handleAudioEnded()
  }
}

function handleAudioEnded() {
  setOrbState("")
  updateStatusMessage("Tap to speak")
  isProcessing = false

  setTimeout(() => {
    DOM.userTranscript.classList.remove("show")
    DOM.assistantTranscript.classList.remove("show")
  }, 1000)
}

function toggleMode() {
  if (currentMode === "voice") {
    currentMode = "chat"
    DOM.voiceContainer.classList.add("hidden")
    DOM.chatContainer.classList.add("active")
    DOM.modeToggle.classList.add("chat-mode")
    DOM.modeToggle.title = "Switch to voice mode"
    renderChatHistory()
    DOM.chatInput.focus()
  } else {
    currentMode = "voice"
    DOM.chatContainer.classList.remove("active")
    DOM.voiceContainer.classList.remove("hidden")
    DOM.modeToggle.classList.remove("chat-mode")
    DOM.modeToggle.title = "Switch to text mode"
  }
}

function renderChatHistory() {
  DOM.chatMessages.innerHTML = ""

  conversationHistory.forEach((entry) => {
    if (entry.type === "user") {
      addChatMessage(entry.message, "user", null, false)
    } else if (entry.type === "assistant") {
      const metadata = {
        intent: entry.intent,
        layer_used: entry.layer_used,
        similarity: entry.similarity
      }
      addChatMessage(entry.message, "assistant", metadata, false)
    }
  })
}

function addChatMessage(text, type, metadata = null, shouldScroll = true) {
  const messageDiv = document.createElement("div")
  messageDiv.className = `chat-message ${type}`

  const textDiv = document.createElement("div")
  textDiv.className = "message-text"
  textDiv.textContent = text
  messageDiv.appendChild(textDiv)

  if (type === "assistant" && metadata) {
    const metaDiv = document.createElement("div")
    metaDiv.className = "message-metadata"
    metaDiv.textContent = `${metadata.intent} · ${metadata.layer_used} · ${metadata.similarity.toFixed(2)}`
    messageDiv.appendChild(metaDiv)
  }

  DOM.chatMessages.appendChild(messageDiv)
  if (shouldScroll) DOM.chatMessages.scrollTop = DOM.chatMessages.scrollHeight
}

function addLoadingIndicator() {
  const loadingDiv = document.createElement("div")
  loadingDiv.className = "chat-message assistant loading-indicator"
  loadingDiv.id = "loadingIndicator"

  for (let i = 0; i < 3; i++) {
    const dot = document.createElement("span")
    dot.className = "loading-dot"
    loadingDiv.appendChild(dot)
  }

  DOM.chatMessages.appendChild(loadingDiv)
  DOM.chatMessages.scrollTop = DOM.chatMessages.scrollHeight
}

function removeLoadingIndicator() {
  const loadingIndicator = document.getElementById("loadingIndicator")
  if (loadingIndicator) loadingIndicator.remove()
}

function sendTextMessage() {
  const message = DOM.chatInput.value.trim()

  if (!message || pendingInput || checkoutPending || checkoutRetry || isRecording) return

  if (!isConnected) {
    addChatMessage("Not connected to server", "system", null)
    return
  }

  const displayMessage = DOM.cartPanel.hidden ? message : message.replace(
    /(?<![A-Za-z0-9_-])(?:[A-Za-z0-9_-]{43,}|[a-fA-F0-9]{32}(?![A-Za-z0-9_-]))/g,
    "[redacted]"
  )
  addChatMessage(displayMessage, "user", null)
  DOM.chatInput.value = ""
  DOM.sendBtn.disabled = true

  addLoadingIndicator()

  pendingInput = "text_input"
  updateCheckoutControls()
  socket.emit("text_input", { text: message })
}

function renderCart(cart) {
  if (cartRevision !== null && cart.revision < cartRevision) return false
  cartRevision = cart.revision
  if (checkoutChallenge && checkoutChallenge.cart_revision !== cart.revision) {
    clearCheckout("Cart changed. Request a new checkout review.")
  }
  const amount = (cents) => dollars.format(cents / 100)
  DOM.cartSubtotal.textContent = amount(cart.subtotal_cents)
  const lines = cart.lines.map((line) => {
    const item = document.createElement("li")
    item.textContent = `${line.quantity} × ${line.size} ${line.display_name} · ${amount(line.unit_price_cents)} each · ${amount(line.subtotal_cents)}`
    return item
  })
  if (!lines.length) {
    const item = document.createElement("li")
    item.textContent = "Your cart is empty."
    lines.push(item)
  }
  DOM.cartItems.replaceChildren(...lines)
  return true
}

function updateCheckoutControls() {
  DOM.checkoutControls.hidden = !checkoutChallenge
  const disabled = !checkoutChallenge || !isConnected || checkoutPending || pendingInput !== null || isRecording
  DOM.confirmCheckout.disabled = disabled
  DOM.cancelCheckout.disabled = disabled || checkoutRetry
  DOM.confirmCheckout.textContent = checkoutRetry ? "Retry confirmation" : "Confirm local order"
}

function clearCheckout(message = "") {
  checkoutChallenge = null
  checkoutRetry = false
  DOM.checkoutStatus.textContent = message
  updateCheckoutControls()
}

function applyTurnCart(data) {
  if (data.cart && !renderCart(data.cart)) return
  if (data.action?.code === "confirmation_expired") {
    clearCheckout("The checkout review expired. Request a new review.")
  } else if (data.checkout_review) {
    clearCheckout("Checkout review requested.")
  }
  updateCheckoutControls()
}

function sendCheckout(event) {
  if (!checkoutChallenge || !isConnected || checkoutPending || pendingInput || isRecording) return
  const connectionId = socket.id
  const confirming = event === "confirm_checkout"
  if (!confirming && checkoutRetry) return
  const payload = confirming ? { token: checkoutChallenge.token } : {}
  checkoutPending = true
  DOM.checkoutStatus.textContent = confirming ? "Confirming checkout…" : "Canceling review…"
  updateCheckoutControls()

  socket.timeout(10000).emit(event, payload, (error, result) => {
    if (connectionId !== socket.id) return
    checkoutPending = false
    if (error || !result) {
      checkoutRetry = confirming
      DOM.checkoutStatus.textContent = confirming
        ? "No confirmation response received. Retry confirmation before editing the cart."
        : "No cancellation response received. You can retry."
      updateCheckoutControls()
      return
    }
    if (result.cart) renderCart(result.cart)
    if (result.ok) {
      clearCheckout(result.receipt ? "" : result.message)
      if (result.receipt) {
        DOM.orderReceipt.textContent = result.message
        DOM.orderReceipt.hidden = false
        if (result.audio_url) {
          playAudio(result.audio_url, currentMode === "voice" ? DOM.responseAudio : DOM.chatResponseAudio)
        }
      }
    } else if (["persistence_error", "turn_busy", "internal_error"].includes(result.code)) {
      checkoutRetry = confirming
      DOM.checkoutStatus.textContent = result.message
    } else {
      clearCheckout(result.message)
    }
    updateCheckoutControls()
  })
}

document.addEventListener("DOMContentLoaded", () => {
  console.log("Voice Assistant initializing...")

  try {
    initializeDOM()
    initializeEventListeners()
    socket.connect()
    console.log("Voice Assistant initialized successfully")
  } catch (error) {
    console.error("Failed to initialize Voice Assistant:", error)
  }
})
