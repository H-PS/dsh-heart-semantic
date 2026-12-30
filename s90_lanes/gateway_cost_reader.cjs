"use strict"

// Read only export_cost's exact ASCII encoding. The host supplies a separately
// verified operation, invoice position and read time on an authorized channel.
const fields = ["as_of_utc", "calls", "cost_status", "cost_units", "costs",
    "known_partial", "operation", "schema", "status", "through", "unresolved"]
const charge = ["cost_units", "position", "provider", "source", "version"]
const states = new Set(["completed", "failed", "cancelled", "unknown", "rejected", "degraded"])

function check(valid) {
    if (!valid) throw new TypeError("Invalid gateway cost record")
}

function exact(value, expected) {
    check(value && typeof value === "object" && !Array.isArray(value))
    const names = Object.keys(value)
    check(names.length === expected.length && names.every((name, i) => name === expected[i]))
}

function identifier(value) {
    return typeof value === "string" && /^[A-Za-z][A-Za-z0-9_.-]{0,63}$/.test(value)
}

function units(value) {
    check(typeof value === "string" && /^(0|[1-9][0-9]*)$/.test(value))
    return BigInt(value)
}

function readCost(text, operation, through, asOfUtc) {
    check(typeof text === "string")
    let packet
    try {
        packet = JSON.parse(text)
    } catch {
        throw new TypeError("Malformed gateway cost record")
    }
    exact(packet, fields)
    check(packet.schema === "heart.gateway.cost.decimal.v1" && states.has(packet.status))
    check(identifier(operation) && packet.operation === operation)
    check(Number.isSafeInteger(through) && through >= 0 && through <= 256 && packet.through === through)
    check(Number.isSafeInteger(asOfUtc) && asOfUtc >= 0 && asOfUtc < 253402214400 &&
        packet.as_of_utc === asOfUtc)
    check(Array.isArray(packet.costs) && packet.calls === packet.costs.length)
    const providers = new Set()
    let position = 0, missing = 0, subtotal = 0n, invoices = 0
    for (const item of packet.costs) {
        exact(item, charge)
        check(Number.isSafeInteger(item.position) && item.position > position)
        position = item.position
        check(identifier(item.provider) && !providers.has(item.provider))
        providers.add(item.provider)
        check(units(item.version) > 0n)
        if (item.source === "unknown") {
            check(item.cost_units === null)
            missing++
        } else {
            check(item.source === "invoice" || item.source === "receipt")
            const cost = units(item.cost_units)
            if (item.source === "invoice") {
                check(cost < 2n ** 53n)
                invoices++
            }
            subtotal += cost
        }
        Object.freeze(item)
    }
    check(invoices <= through && missing === packet.unresolved && units(packet.known_partial) === subtotal)
    const complete = packet.calls > 0 && missing === 0
    check(packet.cost_status === (complete ? "known" : "unknown"))
    check(complete ? units(packet.cost_units) === subtotal : packet.cost_units === null)
    if (!position) check(["rejected", "unknown", "cancelled"].includes(packet.status))
    else check(packet.status !== "rejected")
    if (packet.status === "completed") check(position === 1)
    if (packet.status === "degraded") check(position > 1)
    // The producer sorts keys and emits compact JSON. A parse/serialize
    // mismatch also catches duplicate names and rounded JSON numbers.
    check(JSON.stringify(packet) === text)
    Object.freeze(packet.costs)
    return Object.freeze(packet)
}

module.exports = {readCost}
