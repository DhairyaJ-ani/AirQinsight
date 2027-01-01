import type { Metadata } from 'next';
import './globals.css';
import MapKeyNotice from './components/MapKeyNotice';
import { AuthProvider } from '@/lib/auth-context';
import { UploadProvider } from '@/lib/upload-context';

// Runs before the first paint, so a light page never flashes dark. Dark unless the user chose light (lib/theme.ts).
const THEME_SCRIPT = `try{if(localStorage.getItem('airq-theme')==='light')document.documentElement.classList.add('light')}catch(e){}`;

export const metadata: Metadata = {
  title: 'AirQ Insight | Satellite Air Quality Downscaling & Geospatial Intelligence',
  description:
    'AI/ML-powered satellite observation downscaling platform. Ingests TROPOMI Sentinel-5P NO2 rasters, fills cloud gaps, models wind advection dispersion, and attributes point-source pollution.',
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="en" className="h-full antialiased" suppressHydrationWarning>
      <head>
        <script dangerouslySetInnerHTML={{ __html: THEME_SCRIPT }} />
      </head>
      <body
        suppressHydrationWarning
        className="h-full bg-core text-fg flex flex-col overflow-hidden selection:bg-[#3b82f6]/30 selection:text-fg font-sans"
      >
        <MapKeyNotice />
        <AuthProvider>
          <UploadProvider>
            <div className="flex flex-col h-full w-full overflow-hidden">
              <div className="flex-1 min-h-0 w-full overflow-y-auto relative">
                {children}
              </div>
            </div>
          </UploadProvider>
        </AuthProvider>
      </body>
    </html>
  );
}
