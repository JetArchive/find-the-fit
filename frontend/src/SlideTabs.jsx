import React, { useRef, useState, useEffect } from "react";
import { motion } from "framer-motion";

const TABS = ["Home", "Features"];

export const SlideTabs = ({ onChange }) => {
  const [position, setPosition] = useState({
    left: 0,
    width: 0,
    opacity: 0,
  });
  const [selected, setSelected] = useState(0);
  const tabsRef = useRef([]);

  useEffect(() => {
    const selectedTab = tabsRef.current[selected];
    if (selectedTab) {
      const { width } = selectedTab.getBoundingClientRect();
      setPosition({
        left: selectedTab.offsetLeft,
        width,
        opacity: 1,
      });
    }
  }, [selected]);

  return (
    <ul
      onMouseLeave={() => {
        const selectedTab = tabsRef.current[selected];
        if (selectedTab) {
          const { width } = selectedTab.getBoundingClientRect();
          setPosition({
            left: selectedTab.offsetLeft,
            width,
            opacity: 1,
          });
        }
      }}
      className="slide-tabs"
    >
      {TABS.map((tab, i) => (
        <Tab
          key={tab}
          innerRef={(el) => (tabsRef.current[i] = el)}
          setPosition={setPosition}
          onClick={() => {
            setSelected(i);
            if (onChange) {
              onChange(tab.toLowerCase());
            }
          }}
        >
          {tab}
        </Tab>
      ))}

      <Cursor position={position} />
    </ul>
  );
};

const Tab = ({ children, innerRef, setPosition, onClick }) => {
  const handleEnter = (e) => {
    const el = e.currentTarget;
    const { width } = el.getBoundingClientRect();
    setPosition({
      left: el.offsetLeft,
      width,
      opacity: 1,
    });
  };

  return (
    <li
      ref={innerRef}
      onClick={onClick}
      onMouseEnter={handleEnter}
      className="slide-tab"
    >
      {children}
    </li>
  );
};

const Cursor = ({ position }) => {
  return (
    <motion.li
      animate={{
        ...position,
      }}
      className="slide-tab-cursor"
    />
  );
};

