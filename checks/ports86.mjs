import assert from 'node:assert/strict'
import { fetchablePort } from '../source/apps/bridge/scripts/lib/fixture-port.mjs'
for (const value of [6000, 6665, 4190, 10080, 0, 65536, -1, undefined, NaN, 6001.5, '8731'])
  assert.equal(fetchablePort(value), false, 'expected denied port '+String(value))
for (const value of [8731, 3213, 6664, 6670, 6001, 65535])
  assert.equal(fetchablePort(value), true, 'expected allowed port '+value)
console.log('PASS 17 fixture port checks')
