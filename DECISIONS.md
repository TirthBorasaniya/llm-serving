# Decisions

## 1. Continue from the tokens, not from the text

- **Context.** When a server dies, the client has a part of the answer, and another server has to write the rest. vLLM can
  continue an answer from its text. Then the parser of the second server starts within a tool call and takes the rest of
  it for text. Text can get lost as well: a parser holds back a `<` until it knows whether it begins a call, and what the
  first server held back never reaches the client.
- **Decision.** The relay asks for the tokens of every answer and keeps them. The next server continues after exactly
  these tokens. The settings of the request come from the server too (`render`), so the relay does not have to translate
  them.
- **Alternatives.** Holding every call back until it is complete, and writing it again after a break, works with every
  version of vLLM. The client would wait for each call, long calls would be written twice, and a second call could only be
  repeated if the first one was held back as well.
- **Consequences.** The servers need `--enable-scale-out`. The tokens of the prompt come with the first event, which
  makes that event large if the prompt is long. The rest of an answer has the same chances as without a break, at any
  temperature, but on a GPU it does not have to be the same word for word.

## 2. vLLM parses, not the relay

- **Context.** vLLM knows dozens of formats for tool calls, and each parser has habits of its own.
- **Decision.** After a break, a server parses all tokens of the answer, the old and the new ones (`derender`).
- **Alternatives.** Parsers in Go would have to repeat every habit, or the two halves of an answer would not fit.
- **Consequences.** The relay works for every format that vLLM can read, and with thinking before a call. It costs one
  more request each time.

## 3. Parse in one piece and send the difference

- **Context.** `derender` can also repeat the stream event by event. For some formats, the time for that grows with the
  square of the length, because the arguments are converted again for every event. Long calls are common, and this work
  slows down all answers of the server.
- **Decision.** The server parses the answer in one piece. The relay checks that the result begins with what the client
  has, and sends the rest. During a long answer, it repeats this so rarely that parsing takes at most a tenth of the time.
- **Alternatives.** Repeating every event gives the exact state of the first parser.
- **Consequences.** In the middle of an answer, one piece can lag behind the stream, for example by a line break between
  two calls. Then nothing is sent until it has caught up. If the two contradict each other, the client gets an error
  instead of a wrong call.

## 4. The server that writes says why an answer has ended

- **Context.** An answer can reach its limit of tokens within a call. The server that writes reports `length`. In vLLM
  0.32, the parser reports `tool_calls` for every answer that has a call, and the arguments are closed so that they look
  complete. An agent would then write half a file.
- **Decision.** The relay takes the reason from the server that writes. It asks the parser only if the model has ended
  the answer itself.
- **Alternatives.** Trusting the parser is simpler and right for nearly all answers.
- **Consequences.** A call that was cut off by the limit is recognizable, as without a break.

## 5. Drop the token that ends an answer

- **Context.** The last token of an answer has no text in a normal stream. If it is parsed, some parsers of vLLM pass it
  on as text, `<|im_end|>`.
- **Decision.** It is counted, but not parsed.
- **Alternatives.** Removing the text afterwards would need a list for every model.
- **Consequences.** Answers with stop words are not continued, because there the text ends before the last token.

## 6. A silent server is a dead one

- **Context.** A process that is killed closes its connections. A computer without power does not, and a reset can get
  lost if it overtakes data.
- **Decision.** A server that sends nothing for a set time within an answer counts as dead. Only waiting for the server
  counts, and not the time that a slow client takes.
- **Alternatives.** A check of the server's health does not notice a single stream that is stuck.
- **Consequences.** A false alarm costs work, but the answer is still right. The time has to be longer than the pauses of
  a busy server.

## 7. The number of servers that get an answer is limited

- **Context.** A request can be the reason why a server dies. If it is passed on after every death, it takes down one
  server after the other.
- **Decision.** An answer that has lost three servers gets no other one.
- **Alternatives.** Trying until an answer is complete.
- **Consequences.** The client gets an error, also if the three servers died for another reason.

## 8. Test with recordings and with vLLM's own code

- **Context.** A fake server that is written from the documentation has the same misunderstandings as the relay.
- **Decision.** The fake replays recordings of vLLM's own API server and refuses requests that do not fit. The recordings
  come from that server with a script in place of the model: templates, streams, and parsers are the real ones.
- **Alternatives.** The simulator of llm-d can break streams, but it makes up its text, and its documentation does not
  say how it treats tokens and continued answers.
- **Consequences.** The tests run anywhere in seconds. A new version of vLLM needs new recordings. Only a real model
  shows whether an answer that is continued from its tokens makes sense, which is what the job for a GPU is for. It has
  confirmed what the tests had found.

## 9. Requests wait in the gateway, not in the servers

- **Context.** vLLM has a queue of its own and works through it in the order in which requests come. A team that sends a
  lot fills it for everybody, and what waits there is lost when the server dies.
- **Decision.** A server only gets what fits into it, a number of answers and a number of tokens. Everything else waits in
  the gateway and gets a server at the last moment.
- **Alternatives.** Priorities could put the queue of vLLM into another order, but every server would only know its own
  requests.
- **Consequences.** Both numbers depend on the GPU and the model. If they are too small, the GPU is idle. If they are too
  large, the queue moves back into the server. They are estimates until they are measured.

## 10. Turns go by work, not by requests

- **Context.** The requests of agents differ a lot. Most tokens of a prompt come from the cache and cost nearly nothing.
  A written token costs several times as much as one that is read.
- **Decision.** Every team has a count of its work, divided by its weight, and the lowest one goes next. An estimate is
  counted when a request gets its turn, and corrected when the answer has ended. A team that was idle starts where the
  others are, so nobody saves up turns.
- **Alternatives.** A limit of requests per team leaves servers idle while others wait. Counting all tokens alike makes
  teams pay for work that the cache has saved.
- **Consequences.** A team that comes late waits until a running answer has ended, because none is stopped for it. Tokens
  from the cache have to count something. They need no work, but they take up room, and a team could fill a server with
  them for free.

## 11. A server is kept for the request that comes first

- **Context.** A large request rarely fits. If smaller ones may go ahead whenever they fit, it waits forever.
- **Decision.** If the first request in line does not fit into its server, nobody else gets that server until it does.
- **Alternatives.** Letting others go ahead for a certain time would use the server better, and needs one more number.
- **Consequences.** Some room is idle until a few answers have ended.

## 12. A session waits for its server as long as moving would cost

- **Context.** If a conversation moves, the new server has to read all of it. If it stays, it may have to wait.
- **Decision.** It waits as long as another server would need to read it again, and then moves. Whatever would have been
  right, this takes at most twice as long.
- **Alternatives.** A fixed time is too long for short conversations and too short for long ones. Always staying makes one
  busy server a problem for all of its sessions.
- **Consequences.** The gateway has to know how fast a server reads, and it can only estimate what a server still has.

## 13. After a death, running answers go first, but only in their own team

- **Context.** The answers of a dead server have to read their prompts again somewhere else, all at once. If they go
  straight to the other servers, everybody has to wait for that.
- **Decision.** They go back into the queue, ahead of all other requests of their team, and are not counted again. Which
  team is next is still decided by the work.
- **Alternatives.** Going ahead of all teams would be better for these clients, and worse for everybody else.
- **Consequences.** If a team has had a lot already, its clients can wait for the rest of an answer. They get a comment
  every five seconds, so that nobody on the way closes the connection.

## 14. A failed answer is a doubt, a failed check is a death

- **Context.** A single answer can fail on a healthy server, and a busy server can be late for a check. If it is given up
  too early, all of its answers start again somewhere else. If too late, more requests run into it.
- **Decision.** When an answer fails, its server gets nothing new until it has passed a check, which happens at once.
  Without a failed answer, only three missed checks in a row count as a death. Answers that still move are not stopped. A
  server that passes its checks and still fails gets a break of four seconds, then eight, up to a minute.
- **Alternatives.** Trusting only checks misses a server whose engine hangs. Trusting only answers needs victims.
- **Consequences.** A computer without power is noticed after about ten seconds.

## 15. A budget counts work and is kept in Redis

- **Context.** A budget should limit what a team costs. The number of tokens does not say that, because most of them come
  from the cache. Several gateways have to count together, and a restart must not begin a new budget.
- **Decision.** Budgets count the same work as the turns. Every team has one number per day in Redis. An estimate is added
  when a request comes, and corrected when its answer has ended. A request is accepted as long as anything is left, and an
  answer is never stopped.
- **Alternatives.** Setting the estimate aside in a second number would show what is certain and what is not. It would
  also stay there forever if a gateway dies. A script inside of Redis could check and count in one step, but adding first
  and looking at the result is just as exact, and needs only two commands. For these, a client library would be the only
  dependency of the program, so it has a small client of its own.
- **Consequences.** The last answers of a day can go over the budget. If a gateway dies, the estimates of its running
  answers stay in the count. Every request asks Redis twice.

## 16. Without Redis, the agents go on

- **Context.** Every request needs the budget, so an outage of Redis could stop all agents.
- **Decision.** If Redis does not answer within a quarter of a second, the gateway counts alone, from the last number that
  it knows. It asks again every second, and adds what Redis has missed. Only a password that Redis refuses at the start is a
  reason not to start, because that does not get better by waiting.
- **Alternatives.** Refusing everything keeps the budget exact and makes Redis the weakest part of the whole system.
- **Consequences.** During an outage, a gateway does not see what the others count, so a team can use more than its budget.
  If an answer of Redis gets lost on the way back, one estimate can count twice.

## 17. Several gateways divide the servers

- **Context.** A gateway knows only its own requests. Two of them would each send as much to a server as fits.
- **Decision.** The configuration says how many gateways there are, and each one uses that part of every server.
- **Alternatives.** Sharing the room through Redis would use all of it at any time. Every turn would then depend on Redis,
  and on numbers that are a moment old.
- **Consequences.** Requests have to be spread evenly over the gateways. If one is missing, its part is idle. Teams take
  turns within each gateway, which is fair in total only if they use all gateways alike.

## 18. People go first, and batch jobs have turns of their own

- **Context.** Somebody who sits in front of an agent waits for every answer. A nightly job does not mind.
- **Decision.** As long as a request of a person can go, no batch job does. Both kinds have their own turns, their own
  limit of waiting requests, and their own time to wait, so a large job neither pushes back the people of its team nor
  blocks them.
- **Alternatives.** A lower weight for batch jobs would still let them go first at times. Stopping running jobs would be
  possible, because any answer can be continued, but their prompts would have to be read again.
- **Consequences.** While the servers are full of people, batch jobs wait, and are refused after ten minutes. Somebody who
  comes while jobs fill the servers has to wait until one of their answers has ended.
