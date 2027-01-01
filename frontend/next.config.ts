import type { NextConfig } from "next";

const nextConfig: NextConfig = {
  devIndicators: false,
  output: process.env.NEXT_OUTPUT === 'standalone' ? 'standalone' : undefined, // set in frontend/Dockerfile
  headers: async () => [{
    source: '/:path*',
    headers: [
      { key: 'X-Content-Type-Options', value: 'nosniff' },
      { key: 'X-Frame-Options', value: 'DENY' },
      { key: 'Referrer-Policy', value: 'strict-origin-when-cross-origin' },
      { key: 'Content-Security-Policy', value: "object-src 'none'; base-uri 'self'; frame-ancestors 'none'" },
    ],
  }],
  // the old map page is replaced by the home page
  redirects: async () => [{ source: '/map', destination: '/', permanent: false }],
  allowedDevOrigins: [
    "192.168.29.159",
    "192.168.29.159:3000",
    "localhost:3000",
    "127.0.0.1:3000",
  ],
  // Turbopack config (Next.js 16 default bundler)
  // The webpack alias for maplibre-gl is not needed with Turbopack;
  // maplibre-gl resolves correctly from its package.json exports.
  turbopack: {},
  webpack: (config) => {
    config.resolve.alias = {
      ...config.resolve.alias,
      'maplibre-gl': 'maplibre-gl/dist/maplibre-gl.js',
    }
    return config
  },
};

export default nextConfig;
