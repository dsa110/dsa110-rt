"""HI zoom data product: 32x up-channelised visibilities around the 21-cm line on sb06 (corr node n10).

Binding interface: scratch/hizoom/IMPLEMENTATION_SPEC.md (2026-12-21). Producer: corr_slow on n10 writes spool pairs
into SPOOL_DIR. Downstream (this package): services/hizoom_writer.py (node: spool -> HDF5), pull.py (h23: rsync +
rolling window + latest spectrum), spectrum.py (spectrum JSON), pfb.py (PFB correction matrix K = B inv(A)).

Everything here must import under python 3.8 (h23 casa38 env runs the puller) and 3.11 (node env).
"""
