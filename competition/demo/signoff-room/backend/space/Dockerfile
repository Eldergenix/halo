# The SignOff room's API on a Hugging Face CPU Space; hf_deploy.py stages halo/ and the backend beside this file.
FROM python:3.12-slim
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu "torch>=2.11.0,<2.12.0" \
 && pip install --no-cache-dir "transformers>=5.24.1,<5.25.0" "accelerate>=1.11.0,<1.12.0" "trl>=1.14.2,<1.15.0" \
    "peft>=0.22.0,<0.23.0" "datasets>=5.0.1,<6.0.0" "openai>=1.44.1,<2.0.0" "pydantic>=2.6.4,<3.0.0" \
    fastapi "uvicorn[standard]" httpx jinja2 numpy "mcp>=2.3,<3" "baseten>=0.16,<0.17"
RUN useradd -m -u 1000 user
USER user
WORKDIR /home/user/app
COPY --chown=user . .
ENV PYTHONPATH=/home/user/app:/home/user/app/backend PYTHONUNBUFFERED=1
CMD ["uvicorn", "space:app", "--app-dir", "backend", "--host", "0.0.0.0", "--port", "7860"]
