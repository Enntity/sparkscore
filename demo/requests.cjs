// SPDX-License-Identifier: Apache-2.0
// Stable inputs for paired endpoint runs. A typing frame follows each edit.
const D = require("./data.js");
const fs = require("node:fs");
const path = require("node:path");
function emit(scene, index, state, questions, expected, extra) {
  console.log(JSON.stringify({ id: scene + "-" + index, scene, state, questions, expected, ...extra }));
}
D.inbox.tickets.forEach((ticket, i) => emit("inbox", i, D.inbox.state(ticket), D.inbox.questions));
D.guard.calls.forEach((call, i) => emit("guard", i, D.guard.state(call), D.guard.questions,
  { violates: !call.out }));
let draft = "";
D.typing.script.forEach((action, i) => {
  if (action.pause) return;
  draft = action.del ? draft.slice(0, -action.del) : draft + action.type;
  emit("typing", i, D.typing.state(draft), D.typing.questions);
});
const first = Object.keys(D.claims.questions)[0];
D.claims.docs.forEach((doc, i) => {
  emit("claims-1q", i, D.claims.state(doc), { [first]: D.claims.questions[first] });
  emit("claims", i, D.claims.state(doc), D.claims.questions);
});
const text = fs.readFileSync(path.join(__dirname, D.packs.handbook), "utf8");
const t = D.packs.hero;
emit("handbook", 0, text + "\n\n" + D.packs.state(t), D.packs.questions, t.gold);
[t, ...D.packs.stream].forEach((ticket, i) => {
  const expected = {};
  for (const rule of ticket.rules) {
    const key = D.packs.ruleQuestion[rule];
    expected[key] = ticket.gold[key];
  }
  emit("named", i, D.packs.state(ticket), D.packs.questions, expected, { knowledge_name: D.packs.name });
});
