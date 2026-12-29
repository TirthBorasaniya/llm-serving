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
- **Decision.** The relay does not look for servers itself. It tries only the ones it is given.
- **Alternatives.** Trying until an answer is complete.
- **Consequences.** After the last server, the client gets an error.

## 8. Test with recordings and with vLLM's own code

- **Context.** A fake server that is written from the documentation has the same misunderstandings as the relay.
- **Decision.** The fake replays recordings of vLLM's own API server and refuses requests that do not fit. The recordings
  come from that server with a script in place of the model: templates, streams, and parsers are the real ones.
- **Alternatives.** The simulator of llm-d can break streams, but it makes up its text, and its documentation does not
  say how it treats tokens and continued answers.
- **Consequences.** The tests run anywhere in seconds. A new version of vLLM needs new recordings. Only a real model
  shows whether an answer that is continued from its tokens makes sense, which is what the job for a GPU is for.
