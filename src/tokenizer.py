from tiktoken import Encoding, get_encoding

base = get_encoding("gpt2")
VOCAB_SIZE = base.n_vocab
SYSTEM_ROLE = "system"
USER_ROLE = "user"
ASSISTANT_ROLE = "assistant"
MESSAGE_START = "<|im_start|>"
MESSAGE_END = "<|im_end|>"
EOT_TOKEN = "<|endoftext|>"
EOT_TOKEN_ID = base._special_tokens[EOT_TOKEN]

enc = Encoding(
    name="gpt2_chat",
    pat_str=base._pat_str,
    mergeable_ranks=base._mergeable_ranks,
    special_tokens={
        **base._special_tokens,
        MESSAGE_START: VOCAB_SIZE + 1,
        MESSAGE_END: VOCAB_SIZE + 2
    }
)
