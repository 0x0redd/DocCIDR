import type { NextConfig } from "next";

// The Django API runs on 127.0.0.1:8000 by default (python manage.py runserver --noreload 8000).
const API_URL = process.env.CID_API_URL ?? "http://127.0.0.1:8000";

const nextConfig: NextConfig = {
  experimental: {
    // The first prediction loads TensorFlow / PyTorch and can take longer than the default 30 s.
    proxyTimeout: 300_000,
  },
  async rewrites() {
    return [{ source: "/api/:path*", destination: `${API_URL}/api/:path*` }];
  },
};

export default nextConfig;
