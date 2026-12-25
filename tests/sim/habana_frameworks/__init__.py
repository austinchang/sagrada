"""A stand-in for the Habana software stack, for tests on machines without a card.

It registers a second device ("hpusim") whose memory the host cannot touch, and implements the fused operators the
engine calls with the argument checks and the known defects of the real ones. Code that mixes host and device
tensors, passes a wrong shape, compiles a graph after warm-up or forgets a workaround fails here too.

This is not a performance model and proves nothing about the real driver; ``sagrada doctor`` does that on a card.
"""
