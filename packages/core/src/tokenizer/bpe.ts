
export interface Tokenizer {
  encode(text: string): number[];
  decode(ids: number[]): string;
  readonly vocabSize: number;
}

export class BpeTokenizer implements Tokenizer {
  get vocabSize(): number {
    throw new Error("TODO(ch02): implement BPE vocab");
  }

  encode(_text: string): number[] {
    throw new Error("TODO(ch02): implement BPE encode");
  }

  decode(_ids: number[]): string {
    throw new Error("TODO(ch02): implement BPE decode");
  }
}
