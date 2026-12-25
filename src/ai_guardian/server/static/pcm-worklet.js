// Forwards raw microphone blocks to the page, which batches them.
class PcmTap extends AudioWorkletProcessor {
  process(inputs) {
    const channel = inputs[0][0];
    if (channel) this.port.postMessage(channel.slice());
    return true;
  }
}
registerProcessor("pcm-tap", PcmTap);
