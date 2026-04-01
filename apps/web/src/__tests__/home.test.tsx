import React from "react";
import { render, screen } from "@testing-library/react";
import HomePage from "../app/page";

describe("HomePage", () => {
  it("renders bootstrap title", () => {
    render(<HomePage />);
    expect(screen.getByText("Fast Scenario Detection")).toBeInTheDocument();
  });
});
