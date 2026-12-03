class CourseRecorder extends AudioWorkletProcessor {
  constructor() {
    super();
    this.block = new Float32Array(4096);
    this.length = 0;
  }

  process(inputs) {
    const channels = inputs[0];
    if (!channels?.length) return true;
    for (let index = 0; index < channels[0].length; index += 1) {
      let sum = 0;
      for (const channel of channels) sum += channel[index];
      this.block[this.length++] = sum / channels.length;
      if (this.length === this.block.length) {
        this.port.postMessage({samples: this.block, contextEnd: (currentFrame + index + 1) / sampleRate},
          [this.block.buffer]);
        this.block = new Float32Array(4096);
        this.length = 0;
      }
    }
    return true;
  }
}

registerProcessor("course-recorder", CourseRecorder);
