export default [
  {
    files: ["console/static/**/*.js"],
    languageOptions: {
      globals: Object.fromEntries(
        [
          "document",
          "window",
          "navigator",
          "fetch",
          "FormData",
          "setTimeout",
          "clearTimeout",
        ].map((name) => [name, "readonly"]),
      ),
    },
    rules: {
      "no-undef": "error",
      "no-unused-vars": "error",
      "no-unreachable": "error",
      "no-duplicate-imports": "error",
      "no-const-assign": "error",
      eqeqeq: "error",
    },
  },
];
