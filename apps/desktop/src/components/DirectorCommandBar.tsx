import { useState } from "react";
import { Circle, Sparkles, Wand2 } from "lucide-react";

interface Props {
  isRecording: boolean;
  hasGestures: boolean;
  onDirect: (prompt: string) => void;
  onToggleRecord: () => void;
  onClearGestures: () => void;
}

const CHIPS = [
  "高潮泪腔爆发 + 左侧三度和声 + 副歌前推",
  "玻璃教堂 + 环绕轨道 + 主歌贴耳气声",
  "霓虹体育馆 + 低八度暗影 + 摇曳",
  "重置为录音室纯净单主唱",
];

export function DirectorCommandBar({
  isRecording,
  hasGestures,
  onDirect,
  onToggleRecord,
  onClearGestures,
}: Props) {
  const [prompt, setPrompt] = useState("");

  const submit = () => {
    const trimmed = prompt.trim();
    if (!trimmed) return;
    onDirect(trimmed);
    setPrompt("");
  };

  return (
    <div className="director-bar">
      <Wand2 size={15} color="#46d6c9" style={{ flexShrink: 0 }} />
      <input
        type="text"
        className="director-input"
        placeholder="用自然语言执导声场：例如「高潮泪腔爆发 + 左侧三度和声 + 玻璃教堂」..."
        value={prompt}
        onChange={(e) => setPrompt(e.target.value)}
        onKeyDown={(e) => {
          if (e.key === "Enter") submit();
        }}
      />
      <div className="director-chips">
        {CHIPS.map((c) => (
          <button key={c} className="director-chip" onClick={() => onDirect(c)}>
            {c}
          </button>
        ))}
      </div>
      <button className="cta-cyan" onClick={submit} disabled={!prompt.trim()}>
        <Sparkles size={12} /> 执导
      </button>
      <button className={isRecording ? "rec-active" : ""} onClick={onToggleRecord} title="录制实时舞台与表情手势 (R)">
        <Circle size={9} fill={isRecording ? "#ff7b93" : "currentColor"} />
        {isRecording ? "REC" : "GESTURE"}
      </button>
      {hasGestures && (
        <button onClick={onClearGestures} title="清除已录制的自动化手势">
          清除轨迹
        </button>
      )}
    </div>
  );
}
