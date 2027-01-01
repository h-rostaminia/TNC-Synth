# Input provenance

The software distribution contains numerical summaries only. No raw third-party data or argument values are included. Keep data outside the repository. Digests below are SHA-256 over the exact bytes.

## MCP-Atlas

MCP-Atlas by [ScaleAI](https://huggingface.co/datasets/ScaleAI/MCP-Atlas) is distributed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Use [MCP-Atlas.parquet at revision 8c563b55](https://huggingface.co/datasets/ScaleAI/MCP-Atlas/resolve/8c563b55d7c967755f474299848049834d624617/MCP-Atlas.parquet).

    2d7bc052f14cbcb3b8294293481053f7111d256f9c9deaa96f3ff632d19958d0  MCP-Atlas.parquet

The reader projects examples to ordered tool names. It excludes four workflows containing a call outside the enabled list. The service projection takes the prefix before the first underscore. Exact tool names form a second projection. Tasks sharing the same complete prefix sequence stay in the same fold. The software computes aggregate statistics on the derived sequences. These modifications are independent of the dataset publisher.

## Serial microservice samples

Original source: [Alibaba cluster trace program](https://github.com/alibaba/clusterdata). We use the two shuffled input samples distributed in [DOCC Lab's CASPER repository](https://github.com/docc-lab/casper/tree/main/sample-data). Download the original compressed files with the following names. They are inputs to CASPER, not reconstructed output archives. Leave the compressed bytes unchanged.

    2fb48b4b44e875acc2a318ff4f8e54c075b18c10ce693853f98662b645abdab5  2021-shuffled-sample-traces-large.csv.gz
    199d31bb429e9e763f1cfbc0fb39e3bee5d6ed645ca2db65d929f19b566d9b4f  2022-shuffled-sample-traces-large.csv.gz

The extractor groups local sibling requests, excludes ambiguous or boundary-crossing traces, and records the serial predicate. The evaluator selects nonoverlapping groups of at least two calls. Derived files are created in temporary storage in raw mode. Their canonical digests are shown below.

    aee6cd9514e1153feb618b77e682e8064ae7af3625fddd018cd3e7b78cbfb020  2021.jsonl
    836aa4b737c5db036bb8237f328d6aac2924e26a9dc5273c62b5a276349d3a24  2022.jsonl

For trace quality and sample provenance, see D. Huye, L. Liu and R. R. Sambasivan, “Systemizing and Mitigating Topological Inconsistencies in Alibaba's Microservice Call-graph Datasets,” ICPE 2024, pp. 276–285, [doi:10.1145/3629526.3645043](https://doi.org/10.1145/3629526.3645043). See also S. Luo et al., “Characterizing Microservice Dependency and Performance: Alibaba Trace Analysis,” SoCC 2021, and “The Power of Prediction: Microservice Auto Scaling via Workload Learning,” SoCC 2022, as listed in the source documentation.

No third-party data are licensed by the MIT license for the software. Consult the current terms of the original providers before sharing any source or derived input.
