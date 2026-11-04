import Link from "next/link";
import { Icon } from "@/components/Icon";
import type { ModalityConfig } from "@/lib/modalities";

const descriptions: Record<string, string> = {
  rgb: "Classify minerals using RGB camera photo or your own uploaded image",
  microscopic: "Analyze grain structure and texture by uploading microscopic imagery",
  capacitive: "Measure dielectric properties using Raspberry Pi capacitive sensors",
};

export function ModalityCard({ modality }: { modality: ModalityConfig }) {
  const desc = descriptions[modality.key] ?? "Classify using sensor data";

  return (
    <div
      id={`modality-card-${modality.key}`}
      className="group flex flex-col justify-between rounded-md border border-line/60 bg-base-850 p-4 lg:p-5 transition-all duration-300 hover:border-line hover:bg-base-800 shadow-sm"
    >
      <div>
        <div className="flex items-center justify-between">
          <div className="text-[13px] font-semibold text-ink-100">
            {modality.label}
          </div>
          <Icon name={modality.icon} className="h-4 w-4 text-ink-400 group-hover:text-green-400 transition-colors" />
        </div>
        <div className="mt-2 text-[11px] leading-relaxed text-ink-500">
          {desc}
        </div>
      </div>

      <div className="mt-4 pt-3 border-t border-line/40">
        {modality.key === "rgb" ? (
          <div className="grid grid-cols-2 gap-2">
            <Link
              href="/results/rgb?mode=pi"
              className="flex items-center justify-center gap-1.5 rounded bg-green-500/10 hover:bg-green-500/20 text-green-400 border border-green-500/30 px-2.5 py-1.5 text-[11px] font-semibold transition-all hover:scale-[1.02] text-center"
            >
              <Icon name="camera" className="h-3 w-3" />
              Pi Camera
            </Link>
            <Link
              href="/results/rgb?mode=upload"
              className="flex items-center justify-center gap-1.5 rounded bg-base-800 hover:bg-base-750 text-ink-200 border border-line/70 px-2.5 py-1.5 text-[11px] font-semibold transition-all hover:scale-[1.02] text-center"
            >
              <Icon name="cloudUpload" className="h-3 w-3 text-green-400" />
              Upload Image
            </Link>
          </div>
        ) : modality.key === "microscopic" ? (
          <Link
            href="/results/microscopic"
            className="flex w-full items-center justify-center gap-1.5 rounded bg-green-500/10 hover:bg-green-500/20 text-green-400 border border-green-500/30 px-3 py-1.5 text-[11px] font-semibold transition-all hover:scale-[1.02] text-center"
          >
            <Icon name="cloudUpload" className="h-3.5 w-3.5" />
            Upload Image
          </Link>
        ) : (
          <Link
            href="/results/capacitive"
            className="flex w-full items-center justify-center gap-1.5 rounded bg-green-500/10 hover:bg-green-500/20 text-green-400 border border-green-500/30 px-3 py-1.5 text-[11px] font-semibold transition-all hover:scale-[1.02] text-center"
          >
            <Icon name="capacitive" className="h-3.5 w-3.5" />
            Scan with Pi
          </Link>
        )}
      </div>
    </div>
  );
}
