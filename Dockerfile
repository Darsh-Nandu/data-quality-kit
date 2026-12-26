FROM python:3.13-slim AS build
WORKDIR /src
COPY pyproject.toml README.md LICENSE.md ./
COPY dqk ./dqk
RUN pip wheel --no-cache-dir --wheel-dir /wheels ".[ui,parquet]"

FROM python:3.13-slim
COPY --from=build /wheels /wheels
RUN pip install --no-cache-dir --no-index --find-links /wheels "dataqualitykit[ui,parquet]" && rm -rf /wheels \
    && useradd --create-home dqk && mkdir /data && chown dqk /data
USER dqk
# Mount a volume here to keep past runs.
ENV DQK_HOME=/data
EXPOSE 8787
ENTRYPOINT ["dqk"]
CMD ["ui", "--host", "0.0.0.0", "--no-open"]
