/**
 * Subtle Halgakos line-art watermark trace rendered via CSS alpha mask so it
 * adapts cleanly to Dark (Glossarion Purple) and Light (Halgakos Rose) themes.
 */
export function HalgakosTrace({
  className = "",
  align = "center",
  size = "fill",
}: {
  className?: string;
  align?: "center" | "right";
  size?: "fill" | "compact";
}) {
  const posCls =
    size === "compact"
      ? align === "right"
        ? "right-6 bottom-2 h-[176px] justify-end"
        : "inset-x-0 bottom-2 h-[176px] justify-center"
      : align === "right"
        ? "top-2 right-6 bottom-0 justify-end"
        : "top-2 inset-x-0 bottom-0 justify-center";

  return (
    <div
      aria-hidden="true"
      className={`pointer-events-none absolute flex select-none overflow-hidden ${posCls} ${className}`}
    >
      <div className="halgakos-trace-mask h-full aspect-[958/1100] max-w-full" />
    </div>
  );
}
