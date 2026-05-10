FROM rust:1.79 as builder
ARG CARGO_HOME=/usr/local/cargo
ENV CARGO_HOME=${CARGO_HOME}
ENV RUSTFLAGS="-C link-arg=-s"
WORKDIR /usr/src/vcore

# Copy workspace manifests first to leverage Docker layer caching for dependencies.
# If you add a Cargo.lock to the repo, cargo fetch / build will become fully reproducible.
COPY Cargo.toml Cargo.lock* ./
COPY rust/vcore_rust/Cargo.toml rust/vcore_rust/Cargo.toml
COPY service/Cargo.toml service/Cargo.toml

# Fetch dependencies. This creates a cached layer unless manifests change.
RUN apt-get update \
	&& apt-get install -y --no-install-recommends ca-certificates pkg-config build-essential libssl-dev \
	&& rm -rf /var/lib/apt/lists/* \
	&& cargo fetch --locked || cargo fetch

# Now copy the full source tree and build the release binary.
COPY . .

# Build the vcore_service release binary. Use --locked if you maintain a Cargo.lock for reproducible builds.
RUN cargo build --release -p vcore_service

# Final minimal runtime image
FROM debian:bookworm-slim as runtime
ENV TZ=UTC
RUN apt-get update \
	&& apt-get install -y --no-install-recommends ca-certificates tzdata \
	&& rm -rf /var/lib/apt/lists/*

# Create a non-root user for improved security
RUN groupadd --gid 1000 vcore && useradd --uid 1000 --gid vcore --create-home vcore

# Copy the statically-built binary from the builder stage
COPY --from=builder /usr/src/vcore/target/release/vcore_service /usr/local/bin/vcore_service

# Ensure binary is owned by non-root user and is executable
RUN chown vcore:vcore /usr/local/bin/vcore_service && chmod 0755 /usr/local/bin/vcore_service

USER vcore
WORKDIR /home/vcore

EXPOSE 8080
ENTRYPOINT ["/usr/local/bin/vcore_service"]
