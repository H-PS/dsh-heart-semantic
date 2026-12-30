"use strict"
const {readCost} = require("../s90_lanes/gateway_cost_reader.cjs")
const fs = require("node:fs")
const batch = JSON.parse(fs.readFileSync(0, "utf8"))
const rows = batch.map(args => {
    try {
        return readCost(...args)
    } catch (error) {
        if (!(error instanceof TypeError)) throw error
        return null
    }
})
process.stdout.write(JSON.stringify({node:process.version, rows}))
