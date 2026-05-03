import React, { useRef, useState, useEffect, useCallback } from "react";
import {
  StyleSheet,
  View,
  Text,
  SafeAreaView,
  ActivityIndicator,
  Dimensions,
  TouchableOpacity,
  Animated,
} from "react-native";
import { CameraView, useCameraPermissions } from "expo-camera";

// ─── Configuration ──────────────────────────────────────────────────────────
// Replace with your computer's local IP address (from ipconfig)
// Your phone and computer must be on the same Wi-Fi network
const API_URL = "http://192.168.29.95:8000/analyze";
const CAPTURE_INTERVAL_MS = 1500; // Capture every 1.5 seconds
const IMAGE_QUALITY = 0.6; // Increased quality for better expression detection

// ─── Types ──────────────────────────────────────────────────────────────────
interface AnalysisResult {
  age: number;
  gender: string;
  emotion: string;
}

// ─── Emotion Helpers ────────────────────────────────────────────────────────
const EMOTION_EMOJIS: Record<string, string> = {
  happy: "😊",
  sad: "😢",
  angry: "😠",
  neutral: "😐",
  surprise: "😲",
  fear: "😨",
  disgust: "🤢",
  contempt: "😏",
};

const EMOTION_COLORS: Record<string, string> = {
  happy: "#4ADE80",
  sad: "#60A5FA",
  angry: "#F87171",
  neutral: "#A78BFA",
  surprise: "#FBBF24",
  fear: "#F472B6",
  disgust: "#34D399",
  contempt: "#FB923C",
};

const { width: SCREEN_W, height: SCREEN_H } = Dimensions.get("window");

// ─── Main Component ─────────────────────────────────────────────────────────
export default function CameraScreen() {
  const cameraRef = useRef<CameraView>(null);
  const [permission, requestPermission] = useCameraPermissions();
  const [result, setResult] = useState<AnalysisResult | null>(null);
  const [isAnalyzing, setIsAnalyzing] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [frameCount, setFrameCount] = useState(0);
  const [facing, setFacing] = useState<"front" | "back">("front");

  // Animated values
  const pulseAnim = useRef(new Animated.Value(1)).current;
  const cardAnim = useRef(new Animated.Value(0)).current;
  const scanLineAnim = useRef(new Animated.Value(0)).current;

  // Pulse animation for the scanning indicator
  useEffect(() => {
    const pulse = Animated.loop(
      Animated.sequence([
        Animated.timing(pulseAnim, {
          toValue: 1.15,
          duration: 800,
          useNativeDriver: true,
        }),
        Animated.timing(pulseAnim, {
          toValue: 1,
          duration: 800,
          useNativeDriver: true,
        }),
      ])
    );
    pulse.start();
    return () => pulse.stop();
  }, []);

  // Scan line animation
  useEffect(() => {
    const scan = Animated.loop(
      Animated.sequence([
        Animated.timing(scanLineAnim, {
          toValue: 1,
          duration: 2000,
          useNativeDriver: true,
        }),
        Animated.timing(scanLineAnim, {
          toValue: 0,
          duration: 2000,
          useNativeDriver: true,
        }),
      ])
    );
    scan.start();
    return () => scan.stop();
  }, []);

  // Card slide-in animation when results arrive
  useEffect(() => {
    if (result) {
      Animated.spring(cardAnim, {
        toValue: 1,
        friction: 8,
        tension: 40,
        useNativeDriver: true,
      }).start();
    }
  }, [result]);

  // ─── Frame Capture Loop ─────────────────────────────────────────────────
  useEffect(() => {
    if (!permission?.granted) return;

    const interval = setInterval(async () => {
      if (isAnalyzing || !cameraRef.current) return;

      try {
        setIsAnalyzing(true);
        setError(null);

        // Capture frame as base64
        const photo = await cameraRef.current.takePictureAsync({
          quality: IMAGE_QUALITY,
          base64: true,
          shutterSound: false,
        });

        if (!photo?.base64) {
          setIsAnalyzing(false);
          return;
        }

        setFrameCount((c) => c + 1);

        // Send to backend
        const response = await fetch(API_URL, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ image: photo.base64 }),
        });

        if (!response.ok) {
          const errData = await response.json().catch(() => ({}));
          throw new Error(errData.detail || `HTTP ${response.status}`);
        }

        const data: AnalysisResult = await response.json();
        setResult(data);
        setError(null);
      } catch (err: any) {
        setResult(null); // <-- CLEAR STALE DATA
        console.log("Analysis error:", err.message);
        if (err.message?.includes("Network") || err.message?.includes("fetch")) {
          setError("Cannot reach server. Check IP & Wi-Fi.");
        } else if (err.message?.includes("No face")) {
          setError("No face detected");
        } else {
          setError(err.message || "Analysis failed");
        }
      } finally {
        setIsAnalyzing(false);
      }
    }, CAPTURE_INTERVAL_MS);

    return () => clearInterval(interval);
  }, [permission?.granted, isAnalyzing]);

  // ─── Permission Screen ─────────────────────────────────────────────────
  if (!permission) {
    return (
      <View style={styles.centeredContainer}>
        <ActivityIndicator size="large" color="#8B5CF6" />
      </View>
    );
  }

  if (!permission.granted) {
    return (
      <View style={styles.centeredContainer}>
        <View style={styles.permissionCard}>
          <Text style={styles.permissionIcon}>📷</Text>
          <Text style={styles.permissionTitle}>Camera Access</Text>
          <Text style={styles.permissionDesc}>
            This app needs camera access to analyze facial expressions in
            real-time.
          </Text>
          <TouchableOpacity
            style={styles.permissionBtn}
            onPress={requestPermission}
            activeOpacity={0.8}
          >
            <Text style={styles.permissionBtnText}>Grant Permission</Text>
          </TouchableOpacity>
        </View>
      </View>
    );
  }

  // ─── Computed Values ──────────────────────────────────────────────────
  const emotionEmoji = result
    ? EMOTION_EMOJIS[result.emotion] || "🤔"
    : null;
  const emotionColor = result
    ? EMOTION_COLORS[result.emotion] || "#A78BFA"
    : "#A78BFA";

  const scanTranslateY = scanLineAnim.interpolate({
    inputRange: [0, 1],
    outputRange: [-80, 80],
  });

  const cardTranslateY = cardAnim.interpolate({
    inputRange: [0, 1],
    outputRange: [200, 0],
  });

  // ─── Main Render ──────────────────────────────────────────────────────
  return (
    <View style={styles.container}>
      {/* Camera Preview */}
      <CameraView
        ref={cameraRef}
        style={styles.camera}
        facing={facing}
        animateShutter={false}
      />

      {/* Overlay Layer */}
      <SafeAreaView style={styles.overlay}>
        {/* Top Bar */}
        <View style={styles.topBar}>
          <View style={styles.topBarLeft}>
            <Animated.View
              style={[
                styles.statusDot,
                {
                  transform: [{ scale: pulseAnim }],
                  backgroundColor: isAnalyzing ? "#FBBF24" : "#4ADE80",
                },
              ]}
            />
            <Text style={styles.statusText}>
              {isAnalyzing ? "Analyzing..." : "Live"}
            </Text>
          </View>

          <Text style={styles.brandText}>FaceAI</Text>

          <TouchableOpacity
            style={styles.flipBtn}
            onPress={() => setFacing(facing === "front" ? "back" : "front")}
            activeOpacity={0.7}
          >
            <Text style={styles.flipBtnText}>🔄</Text>
          </TouchableOpacity>
        </View>

        {/* Face Scan Frame */}
        <View style={styles.scanFrameContainer}>
          <View style={styles.scanFrame}>
            {/* Corner decorations */}
            <View style={[styles.corner, styles.cornerTL]} />
            <View style={[styles.corner, styles.cornerTR]} />
            <View style={[styles.corner, styles.cornerBL]} />
            <View style={[styles.corner, styles.cornerBR]} />

            {/* Scanning line */}
            <Animated.View
              style={[
                styles.scanLine,
                { transform: [{ translateY: scanTranslateY }] },
              ]}
            />

            {/* Center text */}
            {!result && !error && (
              <Text style={styles.scanHintText}>
                Position your face here
              </Text>
            )}
          </View>
        </View>

        {/* Error Banner */}
        {error && (
          <View style={styles.errorBanner}>
            <Text style={styles.errorText}>⚠ {error}</Text>
          </View>
        )}

        {/* Results Card */}
        {result && (
          <Animated.View
            style={[
              styles.resultCard,
              { transform: [{ translateY: cardTranslateY }] },
            ]}
          >
            {/* Emotion Hero */}
            <View style={styles.emotionHero}>
              <Text style={styles.emotionEmoji}>{emotionEmoji}</Text>
              <View>
                <Text
                  style={[styles.emotionLabel, { color: emotionColor }]}
                >
                  {result.emotion.charAt(0).toUpperCase() +
                    result.emotion.slice(1)}
                </Text>
                <Text style={styles.emotionSub}>Detected Emotion</Text>
              </View>
            </View>

            {/* Divider */}
            <View style={styles.divider} />

            {/* Age & Gender Row */}
            <View style={styles.infoRow}>
              <View style={styles.infoItem}>
                <Text style={styles.infoIcon}>🎂</Text>
                <View>
                  <Text style={styles.infoValue}>{result.age}</Text>
                  <Text style={styles.infoLabel}>Age</Text>
                </View>
              </View>

              <View style={styles.infoSeparator} />

              <View style={styles.infoItem}>
                <Text style={styles.infoIcon}>
                  {result.gender === "Man" ? "👨" : "👩"}
                </Text>
                <View>
                  <Text style={styles.infoValue}>{result.gender}</Text>
                  <Text style={styles.infoLabel}>Gender</Text>
                </View>
              </View>
            </View>

            {/* Frame Counter */}
            <Text style={styles.frameCount}>
              Frame #{frameCount}
            </Text>
          </Animated.View>
        )}
      </SafeAreaView>
    </View>
  );
}

// ─── Styles ─────────────────────────────────────────────────────────────────
const styles = StyleSheet.create({
  container: {
    flex: 1,
    backgroundColor: "#000",
  },
  camera: {
    flex: 1,
  },
  overlay: {
    ...StyleSheet.absoluteFillObject,
    justifyContent: "space-between",
  },
  centeredContainer: {
    flex: 1,
    backgroundColor: "#0A0A0F",
    justifyContent: "center",
    alignItems: "center",
    padding: 24,
  },

  // ── Permission Screen ──
  permissionCard: {
    backgroundColor: "rgba(139, 92, 246, 0.08)",
    borderRadius: 24,
    padding: 32,
    alignItems: "center",
    borderWidth: 1,
    borderColor: "rgba(139, 92, 246, 0.2)",
    width: "100%",
    maxWidth: 340,
  },
  permissionIcon: {
    fontSize: 48,
    marginBottom: 16,
  },
  permissionTitle: {
    fontSize: 22,
    fontWeight: "700",
    color: "#FFF",
    marginBottom: 8,
  },
  permissionDesc: {
    fontSize: 14,
    color: "rgba(255,255,255,0.6)",
    textAlign: "center",
    lineHeight: 20,
    marginBottom: 24,
  },
  permissionBtn: {
    backgroundColor: "#8B5CF6",
    paddingHorizontal: 32,
    paddingVertical: 14,
    borderRadius: 14,
    width: "100%",
    alignItems: "center",
  },
  permissionBtnText: {
    color: "#FFF",
    fontSize: 16,
    fontWeight: "600",
  },

  // ── Top Bar ──
  topBar: {
    flexDirection: "row",
    justifyContent: "space-between",
    alignItems: "center",
    paddingHorizontal: 20,
    paddingTop: 12,
    paddingBottom: 8,
  },
  topBarLeft: {
    flexDirection: "row",
    alignItems: "center",
    backgroundColor: "rgba(0,0,0,0.5)",
    paddingHorizontal: 12,
    paddingVertical: 6,
    borderRadius: 20,
  },
  statusDot: {
    width: 8,
    height: 8,
    borderRadius: 4,
    marginRight: 6,
  },
  statusText: {
    color: "#FFF",
    fontSize: 12,
    fontWeight: "600",
    letterSpacing: 0.5,
  },
  brandText: {
    color: "#FFF",
    fontSize: 18,
    fontWeight: "800",
    letterSpacing: 1,
    textShadowColor: "rgba(139, 92, 246, 0.5)",
    textShadowOffset: { width: 0, height: 0 },
    textShadowRadius: 12,
  },
  flipBtn: {
    backgroundColor: "rgba(0,0,0,0.5)",
    width: 40,
    height: 40,
    borderRadius: 20,
    justifyContent: "center",
    alignItems: "center",
  },
  flipBtnText: {
    fontSize: 18,
  },

  // ── Scan Frame ──
  scanFrameContainer: {
    flex: 1,
    justifyContent: "center",
    alignItems: "center",
  },
  scanFrame: {
    width: SCREEN_W * 0.65,
    height: SCREEN_W * 0.65 * 1.2,
    borderRadius: 24,
    justifyContent: "center",
    alignItems: "center",
    overflow: "hidden",
  },
  corner: {
    position: "absolute",
    width: 28,
    height: 28,
    borderColor: "#8B5CF6",
  },
  cornerTL: {
    top: 0,
    left: 0,
    borderTopWidth: 3,
    borderLeftWidth: 3,
    borderTopLeftRadius: 12,
  },
  cornerTR: {
    top: 0,
    right: 0,
    borderTopWidth: 3,
    borderRightWidth: 3,
    borderTopRightRadius: 12,
  },
  cornerBL: {
    bottom: 0,
    left: 0,
    borderBottomWidth: 3,
    borderLeftWidth: 3,
    borderBottomLeftRadius: 12,
  },
  cornerBR: {
    bottom: 0,
    right: 0,
    borderBottomWidth: 3,
    borderRightWidth: 3,
    borderBottomRightRadius: 12,
  },
  scanLine: {
    position: "absolute",
    width: "80%",
    height: 2,
    backgroundColor: "rgba(139, 92, 246, 0.6)",
    borderRadius: 1,
    shadowColor: "#8B5CF6",
    shadowOffset: { width: 0, height: 0 },
    shadowOpacity: 0.8,
    shadowRadius: 8,
  },
  scanHintText: {
    color: "rgba(255,255,255,0.5)",
    fontSize: 13,
    fontWeight: "500",
    letterSpacing: 0.3,
  },

  // ── Error ──
  errorBanner: {
    marginHorizontal: 20,
    marginBottom: 8,
    backgroundColor: "rgba(239, 68, 68, 0.15)",
    borderRadius: 12,
    paddingVertical: 10,
    paddingHorizontal: 16,
    borderWidth: 1,
    borderColor: "rgba(239, 68, 68, 0.3)",
  },
  errorText: {
    color: "#F87171",
    fontSize: 13,
    textAlign: "center",
    fontWeight: "500",
  },

  // ── Result Card ──
  resultCard: {
    marginHorizontal: 16,
    marginBottom: 20,
    backgroundColor: "rgba(15, 15, 25, 0.85)",
    borderRadius: 24,
    padding: 20,
    borderWidth: 1,
    borderColor: "rgba(139, 92, 246, 0.15)",
    // Glassmorphism
    shadowColor: "#8B5CF6",
    shadowOffset: { width: 0, height: -4 },
    shadowOpacity: 0.15,
    shadowRadius: 20,
    elevation: 10,
  },
  emotionHero: {
    flexDirection: "row",
    alignItems: "center",
    gap: 14,
  },
  emotionEmoji: {
    fontSize: 42,
  },
  emotionLabel: {
    fontSize: 24,
    fontWeight: "800",
    letterSpacing: 0.5,
  },
  emotionSub: {
    fontSize: 11,
    color: "rgba(255,255,255,0.4)",
    fontWeight: "500",
    letterSpacing: 0.5,
    marginTop: 2,
  },
  divider: {
    height: 1,
    backgroundColor: "rgba(255,255,255,0.08)",
    marginVertical: 16,
  },
  infoRow: {
    flexDirection: "row",
    justifyContent: "space-around",
    alignItems: "center",
  },
  infoItem: {
    flexDirection: "row",
    alignItems: "center",
    gap: 10,
  },
  infoIcon: {
    fontSize: 28,
  },
  infoValue: {
    fontSize: 20,
    fontWeight: "700",
    color: "#FFF",
  },
  infoLabel: {
    fontSize: 11,
    color: "rgba(255,255,255,0.4)",
    fontWeight: "500",
    letterSpacing: 0.3,
  },
  infoSeparator: {
    width: 1,
    height: 36,
    backgroundColor: "rgba(255,255,255,0.08)",
  },
  frameCount: {
    textAlign: "center",
    fontSize: 10,
    color: "rgba(255,255,255,0.2)",
    marginTop: 12,
    fontWeight: "500",
  },
});
