# The vLLM image used here was an aarch64/sm_121 build of vLLM main (0.1.dev20073+g8e685d198, torch 2.13.0+cu130).
# Any vLLM image that runs on the Spark should do; the plugin is pure Python.
FROM vllm/vllm-openai:latest
RUN pip install --no-cache-dir --no-deps aleph-alpha-inference==1.0.0
