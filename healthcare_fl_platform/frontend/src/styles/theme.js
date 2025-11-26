import React from 'react';

const colors = {
    darkBlue: '#0A3D62',
    teal: '#1ABC9C',
    white: '#FFFFFF',
    lightGray: '#F2F4F8',
    alertRed: '#E74C3C',
    darkGray: '#34495E',
    lightText: '#7F8C8D',
};

export const GlobalStyles = `
  * {
    margin: 0;
    padding: 0;
    box-sizing: border-box;
  }

  body {
    font-family: 'Inter', 'Roboto', 'Nunito Sans', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
    background-color: ${colors.lightGray};
    color: ${colors.darkGray};
  }

  html, body, #root {
    height: 100%;
    width: 100%;
  }
`;

export const colors_theme = colors;
