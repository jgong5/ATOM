# The rule the reading follows

Written and committed before any file under either engine's `models/` was opened for #6617.

## What is counted

- **Attention class**: a class in `models/` whose `__init__` builds the engine's KV-cache attention (vLLM `Attention`, SGLang `RadixAttention`), or that inherits one that does.
- **Decoder layer class**: a class in `models/` that builds an attention class as a direct child, or inherits one that does.
- The attentions and blocks of vision and audio towers build neither. They run no step the roofline prices. They are listed apart and not counted.

## What is a launch no matched layer makes

A kernel the card runs over a tensor with a row a token, that the class's own `forward`, or a method or function of `models/` it calls, starts itself:

- a copy: `contiguous`, `clone`, `cat`, `stack`, `repeat`, `repeat_interleave`, an index by a tensor, a `reshape` or `flatten` of a transposed tensor, a `.to()` or `.float()` that changes the format;
- a pad, a fill (`zeros`, `full`, `masked_fill`), an assignment into a slice;
- an elementwise pass: an operator between tensors or a tensor and a number, `sigmoid`, `tanh`, `clamp`, a `where`;
- a reduction, a softmax, a matrix product, a collective, written as a function and not as a module;
- a matched module that one step calls more often than the walk prices it.

Not one: a view (`view`, `split`, `chunk`, `unbind`, `transpose`, `permute`, `squeeze`, `expand`, a slice by numbers, a `reshape` of a tensor in memory order), arithmetic on shapes, work on the host, a `.to()` that changes nothing, a call of a child module (the walk prices or refuses it), a branch no serve on these cards takes. A launch under a branch that the model's config decides counts, and the branch is written down.

The residual additions and scalings that `_arithmetic` in `compass/engines/__init__.py` already reads are a column of their own.

## Which mode

The reader speaks for an **eager** serve: each operation is one launch.
In a **compiled** serve Inductor fuses an operation into any other pointwise or reducing one it meets through views alone: another launch of this list, a residual addition, a norm, a rotary embedding. An operation whose neighbours on both sides are matrix products, attentions, embeddings or collectives stays a launch. Each hand-read launch says which it is.

## The ten classes read by hand first

Of the classes counted above that write their own `forward` and that no walk lists: for each engine and each of the two kinds, keep the longer half by lines of `forward`, sort by the SHA-256 of the qualified name, and take the first 3 attentions and the first 2 decoder layers. Length and name are all that is looked at. Their launches are written to `truth.json` before the reader runs on them.
