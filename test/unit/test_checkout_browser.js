const assert = require("node:assert/strict")
const { readFileSync } = require("node:fs")
const { resolve } = require("node:path")
const { test } = require("node:test")
const { runInNewContext } = require("node:vm")

const source = readFileSync(resolve(__dirname, "../../static/scripts.js"), "utf8")

function fixture() {
  const elements = new Map()
  const handlers = new Map()
  const sent = []
  function element(id) {
    if (!elements.has(id)) {
      const listeners = new Map()
      elements.set(id, {
        textContent: "", value: "", hidden: true,
        disabled: id === "confirmCheckout" || id === "cancelCheckout",
        classList: { toggle() {}, add() {}, remove() {} },
        replaceChildren() {}, remove() {},
        addEventListener(event, handler) { listeners.set(event, handler) },
        click() { listeners.get("click")?.() },
      })
    }
    return elements.get(id)
  }
  const socket = {
    id: "first-connection",
    on(event, handler) { handlers.set(event, handler) },
    emit(event, payload, ack) { sent.push({ event, payload, ack }) },
    connect() {},
    timeout() { return this },
  }
  let ready
  runInNewContext(source, {
    io: () => socket,
    console: { log() {}, error() {} },
    document: {
      addEventListener(_event, handler) { ready = handler },
      getElementById: element,
      querySelector: element,
      createElement: () => element(Symbol()),
    },
  })
  ready()
  const receive = (event, data) => handlers.get(event)(data)
  receive("connect")
  return { element, receive, sent, socket }
}

const cart = (revision, subtotal_cents) => ({ revision, subtotal_cents, lines: [] })
const token = "x".repeat(43)

test("an older cart or challenge cannot re-enable confirmation", () => {
  const { element, receive } = fixture()
  receive("action_state", { cart: cart(2, 4000) })
  receive("text_response", { cart: cart(1, 2000), checkout_review: true })
  receive("checkout_challenge", { token, cart_revision: 1 })
  assert.equal(element("cartSubtotal").textContent, "$40.00")
  assert.equal(element("confirmCheckout").disabled, true)
  receive("checkout_challenge", { token, cart_revision: 2 })
  assert.equal(element("confirmCheckout").disabled, false)
})

test("uncertain confirmation retains the token for retry and blocks cart changes", () => {
  const { element, receive, sent } = fixture()
  receive("action_state", { cart: cart(1, 4000) })
  receive("checkout_challenge", { token, cart_revision: 1 })
  element("confirmCheckout").click()
  assert.equal(sent[0].payload.token, token)
  sent[0].ack(Error("timeout"))
  assert.equal(element("confirmCheckout").disabled, false)
  assert.equal(element("cancelCheckout").disabled, true)
  element("chatInput").value = "add another pizza"
  element("sendBtn").click()
  element("cancelCheckout").click()
  assert.equal(sent.length, 1)
  element("confirmCheckout").click()
  assert.equal(sent[1].payload.token, token)
  sent[1].ack(null, {
    ok: true, cart: cart(2, 0), receipt: { order_id: "receipt" },
    message: "Local demonstration order was recorded.",
  })
  assert.equal(element("orderReceipt").hidden, false)
  assert.equal(element("confirmCheckout").disabled, true)
})

test("a disconnect discards an old confirmation acknowledgement", () => {
  const { element, receive, sent, socket } = fixture()
  receive("action_state", { cart: cart(2, 4000) })
  receive("checkout_challenge", { token, cart_revision: 2 })
  element("confirmCheckout").click()
  receive("disconnect")
  socket.id = "second-connection"
  receive("connect")
  receive("action_state", { cart: cart(0, 0) })
  sent[0].ack(null, {
    ok: true, cart: cart(3, 4000), receipt: { order_id: "old-receipt" }, message: "Old receipt",
  })
  assert.equal(element("cartSubtotal").textContent, "$0.00")
  assert.equal(element("orderReceipt").hidden, true)
  assert.equal(element("confirmCheckout").disabled, true)
})
