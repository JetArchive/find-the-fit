import React, {
  useState,
  useCallback,
  useRef,
  useEffect,
  useMemo,
} from "react";
import { Canvas, useFrame, useThree } from "@react-three/fiber";
import { Float, MeshDistortMaterial } from "@react-three/drei";
import * as THREE from "three";
import gsap from "gsap";
import "./App.css";
import { SlideTabs } from "./SlideTabs.jsx";

// Backend endpoint: receives image + search_type, returns item_name, matches, marketplace links
const API_URL = "http://localhost:5000/find";

const LiquidBackground = () => {
  const meshRef = useRef(null);
  const { viewport } = useThree();

  const uniforms = useMemo(
    () => ({
      uTime: { value: 0 },
      uMouse: { value: new THREE.Vector2(0, 0) },
    }),
    []
  );

  useFrame((state) => {
    const { clock, mouse } = state;
    if (meshRef.current) {
      const material = meshRef.current.material;
      if (material && material.uniforms) {
        material.uniforms.uTime.value = clock.getElapsedTime();
        material.uniforms.uMouse.value.lerp(mouse, 0.05);
      }
    }
  });

  return (
    <mesh ref={meshRef} scale={[viewport.width, viewport.height, 1]}>
      <planeGeometry args={[1, 1]} />
      <shaderMaterial
        transparent
        uniforms={uniforms}
        vertexShader={`
          varying vec2 vUv;
          void main() {
            vUv = uv;
            gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
          }
        `}
        fragmentShader={`
          uniform float uTime;
          uniform vec2 uMouse;
          varying vec2 vUv;
          void main() {
            vec2 uv = vUv;
            float t = uTime * 0.15;
            vec2 m = uMouse * 0.1;
            float color = smoothstep(
              0.0,
              1.0,
              (sin(uv.x * 8.0 + t + m.x * 12.0) + sin(uv.y * 6.0 - t + m.y * 12.0)) * 0.5 + 0.5
            );
            vec3 baseDark = vec3(0.005);
            vec3 baseLight = vec3(0.05);
            vec3 col = mix(baseDark, baseLight, color);
            gl_FragColor = vec4(col, 1.0);
          }
        `}
      />
    </mesh>
  );
};

const Monolith = () => {
  const meshRef = useRef(null);

  useFrame((state) => {
    if (!meshRef.current) return;
    const t = state.clock.getElapsedTime();
    meshRef.current.rotation.y = t * 0.25;
  });

  return (
    <Float speed={2} rotationIntensity={0.5} floatIntensity={1}>
      <mesh ref={meshRef}>
        <icosahedronGeometry args={[13, 1]} />
        <MeshDistortMaterial
          color="#0a0a0a"
          speed={4}
          distort={0.4}
          roughness={0.05}
          metalness={1.0}
        />
      </mesh>
    </Float>
  );
};

export default function App() {
  const [file, setFile] = useState(null);
  const [preview, setPreview] = useState(null);
  const [searchType, setSearchType] = useState("both");
  const [deepSearch, setDeepSearch] = useState(false);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [result, setResult] = useState(null);
  const [showUpload, setShowUpload] = useState(false);
  const [page, setPage] = useState("home");

  const containerRef = useRef(null);
  const revealRef = useRef(null);
  const ctaRef = useRef(null);
  const uploadPanelRef = useRef(null);

  const resetResults = () => {
    setResult(null);
    setError("");
  };

  const handleFileChange = (f) => {
    if (!f) {
      setFile(null);
      setPreview(null);
      resetResults();
      return;
    }
    setFile(f);
    setPreview(URL.createObjectURL(f));
    resetResults();
  };

  const onInputChange = (e) => {
    const f = e.target.files?.[0];
    handleFileChange(f || null);
  };

  const onDrop = useCallback(
    (e) => {
      e.preventDefault();
      const f = e.dataTransfer.files?.[0];
      handleFileChange(f || null);
    },
    [] // eslint-disable-line react-hooks/exhaustive-deps
  );

  const onDragOver = (e) => {
    e.preventDefault();
  };

  const removeImage = () => {
    setFile(null);
    setPreview(null);
    resetResults();
  };

  useEffect(() => {
    const ctx = gsap.context(() => {
      if (revealRef.current) {
        gsap.fromTo(
          revealRef.current,
          { filter: "blur(30px)", opacity: 0, scale: 1.02 },
          {
            filter: "blur(0px)",
            opacity: 1,
            scale: 1,
            duration: 2.2,
            ease: "expo.out",
          }
        );
      }

      const handleMouseMove = (e) => {
        if (!ctaRef.current) return;
        const rect = ctaRef.current.getBoundingClientRect();
        const centerX = rect.left + rect.width / 2;
        const centerY = rect.top + rect.height / 2;
        const dx = e.clientX - centerX;
        const dy = e.clientY - centerY;
        const dist = Math.hypot(dx, dy);

        if (dist < 150) {
          gsap.to(ctaRef.current, {
            x: dx * 0.4,
            y: dy * 0.4,
            duration: 0.6,
          });
        } else {
          gsap.to(ctaRef.current, {
            x: 0,
            y: 0,
            duration: 0.8,
            ease: "elastic.out(1, 0.3)",
          });
        }
      };

      window.addEventListener("mousemove", handleMouseMove);
      return () => window.removeEventListener("mousemove", handleMouseMove);
    }, containerRef);

    return () => ctx.revert();
  }, []);

  useEffect(() => {
    if (!showUpload || !uploadPanelRef.current) return;

    gsap.fromTo(
      uploadPanelRef.current,
      { filter: "blur(30px)", opacity: 0, scale: 1.02, y: 24 },
      {
        filter: "blur(0px)",
        opacity: 1,
        scale: 1,
        y: 0,
        duration: 1.6,
        ease: "expo.out",
      }
    );
  }, [showUpload]);

  const onSubmit = async (e) => {
    e.preventDefault();
    if (!file) {
      setError("Please choose an image first.");
      return;
    }
    setLoading(true);
    setError("");
    setResult(null);

    // POST image to Flask backend; backend runs DINOv2 + ChromaDB (or OpenRouter when deep search)
    const formData = new FormData();
    formData.append("image", file);
    formData.append("search_type", searchType);
    formData.append("deep_search", deepSearch ? "true" : "false");

    try {
      const res = await fetch(API_URL, {
        method: "POST",
        body: formData,
      });
      if (!res.ok) {
        throw new Error(`Request failed with status ${res.status}`);
      }
      const data = await res.json();
      setResult(data);
    } catch (err) {
      setError(err.message || "Failed to search.");
    } finally {
      setLoading(false);
    }
  };

  return (
    <section
      ref={containerRef}
      className="hero-shell"
    >
      <header className="hero-header">
        <SlideTabs
          onChange={(tab) => {
            setPage(tab);
            if (tab === "home") {
              setShowUpload(false);
              setFile(null);
              setPreview(null);
              resetResults();
            }
          }}
        />
      </header>

      <div className="hero-canvas">
        <Canvas camera={{ position: [0, 0, 60], fov: 35 }}>
          <ambientLight intensity={0.4} />
          <spotLight position={[50, 50, 50]} intensity={3} />
          <LiquidBackground />
          <Monolith />
        </Canvas>
      </div>

      <div ref={revealRef} className="hero-inner">
        {page === "home" && (
          <>
            <div className="hero-left">
              <div className="hero-badge">
                <div className="hero-badge-dot">
                  <div className="hero-badge-ping" />
                </div>
                <span className="hero-badge-text">FINDTHEFIT v0.1</span>
              </div>

              <div className="hero-heading">
                <h1 className="hero-title">
                  FIND
                  <br />
                  <span className="hero-title-outline">THE FIT</span>
                </h1>
                <p className="hero-subtitle">
                  Turn outfit inspiration into real pieces you can actually buy.
                </p>
              </div>

              <button
                ref={ctaRef}
                type="button"
                onClick={() => setShowUpload(true)}
                className="hero-cta"
              >
                <div className="hero-cta-icon">
                  <svg
                    width="18"
                    height="18"
                    viewBox="0 0 24 24"
                    fill="none"
                    xmlns="http://www.w3.org/2000/svg"
                  >
                    <path
                      d="M7 17L17 7M17 7H8M17 7V16"
                      strokeWidth="2.5"
                      strokeLinecap="round"
                      strokeLinejoin="round"
                    />
                  </svg>
                </div>
                <span className="hero-cta-text">Find your fit</span>
              </button>
            </div>

            <div className="hero-right">
              {showUpload && (
                <div ref={uploadPanelRef}>
                  <form className="card card-upload" onSubmit={onSubmit}>
                    <div className="upload-header">
                      <h2 className="upload-title">Find your fit</h2>
                      <p className="upload-subtitle">
                        Upload a clothing photo and we&apos;ll locate the
                        closest matches across your favorite marketplaces.
                      </p>
                    </div>

                    <div className="field">
                      <label>Upload clothing image</label>
                      {!preview && (
                        <div
                          className="dropzone"
                          onDrop={onDrop}
                          onDragOver={onDragOver}
                        >
                          <p>
                            Drag &amp; drop an image here, or{" "}
                            <span className="linkish">browse</span>
                          </p>
                          <input
                            type="file"
                            accept="image/*"
                            onChange={onInputChange}
                          />
                        </div>
                      )}

                      {preview && (
                        <div className="image-preview">
                          <div className="image-frame">
                            <img src={preview} alt="Selected item preview" />
                            <button
                              type="button"
                              className="image-close"
                              onClick={removeImage}
                              aria-label="Remove image"
                            >
                              ×
                            </button>
                          </div>
                        </div>
                      )}
                    </div>

                    <div className="field">
                      <label>Search type</label>
                      <select
                        className="select"
                        value={searchType}
                        onChange={(e) => setSearchType(e.target.value)}
                      >
                        <option value="original">
                          Original pieces (Amazon, eBay &amp; StockX)
                        </option>
                        <option value="duplicate">
                          Lookalikes (Temu &amp; Alibaba)
                        </option>
                        <option value="both">Show me everything</option>
                      </select>
                    </div>

                    <div className="field field-inline">
                      <input
                        type="checkbox"
                        id="deep-search"
                        className="deep-search-checkbox"
                        checked={deepSearch}
                        onChange={(e) => setDeepSearch(e.target.checked)}
                      />
                      <label htmlFor="deep-search" className="deep-search-label">
                        Deep search
                      </label>
                    </div>

                    <button
                      className="primary-button"
                      type="submit"
                      disabled={loading}
                    >
                      {loading ? "Finding..." : "Find"}
                    </button>
                  </form>

                  {error && <div className="alert alert-error">{error}</div>}

                  {result && (
                    <div className="card results">
                      <h2>Results</h2>
                      <p className="predicted-name">
                        Matched item: <strong>{result.item_name}</strong>
                      </p>

                      {result.links?.original?.length > 0 &&
                        (result.search_type === "original" ||
                          result.search_type === "both") && (
                          <>
                            <h3>Original pieces</h3>
                            <ul className="link-list">
                              {result.links.original.map(([label, url]) => (
                                <li key={label}>
                                  <a
                                    href={url}
                                    target="_blank"
                                    rel="noopener noreferrer"
                                  >
                                    {label}
                                  </a>
                                </li>
                              ))}
                            </ul>
                          </>
                        )}

                      {result.links?.duplicate?.length > 0 &&
                        (result.search_type === "duplicate" ||
                          result.search_type === "both") && (
                          <>
                            <h3>Lookalikes</h3>
                            <ul className="link-list">
                              {result.links.duplicate.map(([label, url]) => (
                                <li key={label}>
                                  <a
                                    href={url}
                                    target="_blank"
                                    rel="noopener noreferrer"
                                  >
                                    {label}
                                  </a>
                                </li>
                              ))}
                            </ul>
                          </>
                        )}
                    </div>
                  )}
                </div>
              )}
            </div>
          </>
        )}

        {page === "features" && (
          <div className="hero-pricing">
            <div className="card features-card">
              <h2 className="upload-title">How the app works</h2>
              <div className="features-explanation">
                <p>
                  <strong>1. Upload a photo</strong> — Use an image of the clothing or item you want to find (e.g. from a screenshot or photo).
                </p>
                <p>
                  <strong>2. Search</strong> — The app sends your image to the backend. A vision model (DINOv2) converts it into a vector (embedding) that describes its visual content.
                </p>
                <p>
                  <strong>3. Match</strong> — That vector is compared with thousands of product embeddings stored in a cloud database (ChromaDB). The closest matches are returned as “similar products.”
                </p>
                <p>
                  <strong>4. Results</strong> — You get the best-matching product name and links to buy it on marketplaces (e.g. Amazon, eBay, StockX for originals; Temu, Alibaba for lookalikes).
                </p>
                <p>
                  <strong>Deep search</strong> — If you didn’t find the item you’re looking for in our database, tick the <strong>Deep search</strong> option before searching. Your image is then sent to Google Gemini, which identifies the exact product name. That name is used to search across the same marketplaces, so you can still get links even when the item isn’t in our trained catalog.
                </p>
                <p className="features-note">
                  No text or tags are used — matching is done purely by visual similarity using a pre-trained neural network and vector search.
                </p>
              </div>
            </div>
          </div>
        )}
      </div>
    </section>
  );
}

