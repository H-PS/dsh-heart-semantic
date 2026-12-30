// Model a consumer reading monetary units and provider versions without Python.
const fs = require("node:fs")
function integer(value) {
    if (value === null) return null
    if (typeof value === "string" && /^(0|[1-9][0-9]*)$/.test(value)) return BigInt(value).toString()
    if (typeof value === "number" && Number.isInteger(value) && value >= 0) return BigInt(value).toString()
    throw new Error("Invalid unit count")
}
function decode(packet) {
    if (packet === null) return null
    const costs = packet.costs.map(item => ({
        ...item, cost_units: integer(item.cost_units), version: integer(item.version)
    }))
    const subtotal = costs.reduce((n, r) => n + BigInt(r.cost_units ?? "0"), 0n)
    return {
        ...packet, costs, cost_units: integer(packet.cost_units),
        known_partial: integer(packet.known_partial), recomputed: subtotal.toString()
    }
}
const rows = JSON.parse(fs.readFileSync(0, "utf8"))
process.stdout.write(JSON.stringify({node:process.version, rows:rows.map(decode)}))
